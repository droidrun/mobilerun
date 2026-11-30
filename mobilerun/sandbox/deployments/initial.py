"""First deployment and recovery of its staged resources."""

import json

from mobilerun.models.billing import Billing

from .. import clients
from ..documents import build_document
from ..errors import FlowStagingError, SandboxDeploymentConflict, SandboxDeploymentError
from ..flows import (
    check_activation_webhook,
    check_webhook,
    get_flow,
    valid_id,
    valid_version,
)
from ..helpers.deployment import deployment_receipt, wait_ready
from ..models import JSON, Artifact, DeploymentReceipt, OwnershipReceipt
from ..receipts import ReceiptStore, checkpoint, pending_initial, sha256_hex, stage_key


class InitialDeployment:
    """Stage a function and its first flow using a replayable receipt."""

    def __init__(
        self,
        store: ReceiptStore,
        artifact: Artifact,
        selected: str | None,
        mode: Billing,
    ) -> None:
        self.store = store
        self.artifact = artifact
        self.selected = selected
        self.mode = mode

    async def can_replace_version(
        self,
        state: JSON,
        receipt: OwnershipReceipt,
        found: JSON | None,
        flows: list[JSON],
    ) -> bool:
        """Only a rejected, receipt-owned version with no staged flow can be superseded."""
        if flows or receipt.flow_id or receipt.trigger_id or receipt.action_ids:
            return False
        if (
            state["function_pending"]
            or state["flow_pending"]
            or state["document"] is not None
        ):
            return False
        if (
            not receipt.function_id
            or not found
            or found.get("id") != receipt.function_id
        ):
            return False
        version = state["version"]
        if (
            version is None
            or (found.get("latestVersion") or {}).get("version") != version
        ):
            return False
        record = await clients.get_version(
            receipt.function_id, valid_version(version), billing=self.mode
        )
        return record.get("version") == version and record.get("status") == "rejected"

    async def create_function(
        self, receipt: OwnershipReceipt, state: JSON, found: JSON | None
    ) -> OwnershipReceipt:
        """Create or replay the journaled function only; never infer an ID from a name."""
        store, artifact, mode = self.store, self.artifact, self.mode
        key = state["function_key"]
        receipt = store.record_stage(receipt, "function:create", key)
        try:
            result = await clients.create_function(
                receipt.name, artifact.source, key, billing=mode
            )
        except Exception:
            raise SandboxDeploymentError(
                "Sandbox function creation outcome uncertain; retry the original deployment",
                receipt=receipt,
            ) from None
        function_id = valid_id(result.get("id"))
        if receipt.function_id and receipt.function_id != function_id:
            raise SandboxDeploymentConflict(
                "Idempotent function response conflicts with remote state",
                receipt=receipt,
            )
        receipt = store.record_ids(receipt, function_id=function_id)
        version = valid_version((result.get("latestVersion") or {}).get("version"))
        state.update(function_pending=False, version=version)
        receipt = checkpoint(store, receipt, state)
        if found and found.get("id") != function_id:
            raise SandboxDeploymentConflict(
                "Idempotent function response conflicts with remote state",
                receipt=receipt,
            )
        return receipt

    async def deploy(
        self, receipt: OwnershipReceipt, found: JSON | None, visible_flows: list[JSON]
    ) -> DeploymentReceipt:
        store, artifact, mode = self.store, self.artifact, self.mode
        selected = self.selected
        scope, decl = store.scope, artifact.declaration
        state = pending_initial(receipt)
        resuming = state is not None
        if state is None:
            await check_webhook(decl.webhook, receipt, mode)
            if found is None and receipt.function_id:
                raise SandboxDeploymentConflict(
                    "Owned sandbox function is missing", receipt=receipt
                )
            # Completed cleanup starts a new intent, not a replay of deleted creations.
            # Journal position is persisted through the keys below before any request.
            intent_digest = sha256_hex(
                json.dumps([artifact.digest, selected, len(receipt.stages)])
            )
            state = dict(
                stage="initial",
                preview_document=build_document(
                    artifact,
                    "placeholder",
                    1,
                    device=selected,
                ),
                digest=artifact.digest,
                device=selected,
                function_pending=found is None,
                flow_pending=False,
                function_key=stage_key(
                    scope, decl.name, intent_digest, "function:create"
                ),
                flow_key=stage_key(scope, decl.name, intent_digest, "flow:create"),
                version=None,
                document=None,
                status="created" if found is None else "unchanged",
                complete=False,
            )
            receipt = checkpoint(store, receipt, state)
        if state["function_pending"]:
            receipt = await self.create_function(receipt, state, found)
        elif state["version"] is None:
            if found is None:
                raise SandboxDeploymentConflict(
                    "Owned sandbox function is missing", receipt=receipt
                )
            function_id = valid_id(found.get("id"))
            version = valid_version((found.get("latestVersion") or {}).get("version"))
            source = None
            if not state.get("replacing_rejected"):
                await wait_ready(function_id, version, mode, receipt)
                source = await clients.get_source(function_id, version, billing=mode)
            if source == artifact.source:
                status = "unchanged"
            else:
                key = stage_key(scope, decl.name, artifact.digest, "version:create")
                receipt = store.record_stage(receipt, "version:create", key)
                result = await clients.create_version(
                    function_id, artifact.source, key, billing=mode
                )
                version = valid_version(result.get("version"))
                status = "pushed"
            state.update(version=version, status=status)
            receipt = checkpoint(store, receipt, state)
        function_id = valid_id(receipt.function_id)
        version = valid_version(state["version"])
        await wait_ready(function_id, version, mode, receipt)
        receipt = store.record_ids(receipt, digest=artifact.digest)
        if state["flow_pending"]:
            # Replay the exact staged payload before checking external dependencies.
            document = state["document"]
        else:
            document = build_document(artifact, function_id, version, device=selected)
            if (
                document is not None
                and (await clients.validate_document(document, billing=mode)).get(
                    "valid"
                )
                is not True
            ):
                raise SandboxDeploymentError(
                    "Sandbox flow validation failed", receipt=receipt
                )
        if document is not None:
            receipt = await self._stage_flow(
                receipt, state, document, visible_flows, resuming
            )
            return await self.finish_activation(receipt, state, None)
        state["complete"] = True
        receipt = checkpoint(store, receipt, state)
        return deployment_receipt(receipt, artifact, version, state["status"])

    async def _stage_flow(
        self,
        receipt: OwnershipReceipt,
        state: JSON,
        document: JSON,
        visible_flows: list[JSON],
        resuming: bool,
    ) -> OwnershipReceipt:
        store, mode = self.store, self.mode
        key = state["flow_key"]
        if not state["flow_pending"]:
            if resuming:
                await check_webhook(self.artifact.declaration.webhook, receipt, mode)
            payloads = await clients.prepare_action_payloads(document, billing=mode)
            state.update(flow_pending=True, document=document, action_payloads=payloads)
            receipt = checkpoint(store, receipt, state)
        elif not isinstance(state.get("action_payloads"), list):
            raise SandboxDeploymentConflict(
                "Cannot safely replay initial staging without journaled action payloads",
                receipt=receipt,
            )
        receipt = store.record_stage(receipt, "flow:create", key)
        try:
            staged = await clients.create_document(
                document,
                key,
                billing=mode,
                action_payloads=state["action_payloads"],
            )
        except FlowStagingError as exc:
            receipt = store.record_ids(
                receipt,
                flow_id=exc.flow_id or receipt.flow_id,
                trigger_id=exc.trigger_id or receipt.trigger_id,
                action_ids=tuple(dict.fromkeys([*receipt.action_ids, *exc.action_ids])),
            )
            raise SandboxDeploymentError(
                "Sandbox flow staging failed", receipt=receipt
            ) from None
        except Exception:
            raise SandboxDeploymentError(
                "Sandbox flow creation outcome uncertain; retry the original deployment",
                receipt=receipt,
            ) from None
        if not isinstance(staged, dict):
            raise SandboxDeploymentError(
                "Invalid sandbox flow response", receipt=receipt
            )
        flow_id = valid_id(staged.get("flowId"))
        if receipt.flow_id and receipt.flow_id != flow_id:
            raise SandboxDeploymentConflict(
                "Idempotent flow response conflicts with remote state",
                receipt=receipt,
            )
        receipt = store.record_ids(receipt, flow_id=flow_id)
        trigger_id = valid_id(staged.get("triggerId"))
        receipt = store.record_ids(receipt, trigger_id=trigger_id)
        actions = staged.get("actionIds")
        if not isinstance(actions, list) or not actions:
            raise SandboxDeploymentError(
                "Invalid sandbox flow response", receipt=receipt
            )
        action_ids: tuple[str, ...] = ()
        for action in actions:
            action_ids += (valid_id(action),)
            receipt = store.record_ids(receipt, action_ids=action_ids)
        if len(set(action_ids)) != len(document["steps"]) or len(action_ids) != len(
            document["steps"]
        ):
            raise SandboxDeploymentError(
                "Incomplete sandbox action IDs", receipt=receipt
            )
        if any(f.get("id") != flow_id for f in visible_flows):
            raise SandboxDeploymentConflict(
                "Idempotent flow response conflicts with remote state",
                receipt=receipt,
            )
        store.write_yaml(document)
        state.update(flow_pending=False, activation_pending=True)
        return checkpoint(store, receipt, state)

    async def finish_activation(
        self, receipt: OwnershipReceipt, state: JSON, current: bool | None
    ) -> DeploymentReceipt:
        """Close staging only after the flow reflects the journaled activation intent."""
        store, artifact, mode = self.store, self.artifact, self.mode
        flow_id = valid_id(receipt.flow_id)
        target = state.get("enabled", True)
        if target:
            await check_activation_webhook(state["document"], receipt, mode)
        try:
            if current is not target:
                stage = "flow:enable" if target else "flow:disable"
                key = stage_key(store.scope, receipt.name, artifact.digest, stage)
                receipt = store.record_stage(receipt, stage, key)
                operation = clients.enable_flow if target else clients.disable_flow
                updated = await operation(flow_id, billing=mode)
                if (
                    not isinstance(updated, dict)
                    or updated.get("enabled") is not target
                ):
                    raise ValueError("Activation not confirmed")
            if (await get_flow(flow_id, mode))["enabled"] is not target:
                raise ValueError("Activation not confirmed")
        except Exception:
            raise SandboxDeploymentError(
                "Sandbox flow activation failed or uncertain", receipt=receipt
            ) from None
        state["complete"] = True
        receipt = checkpoint(store, receipt, state)
        return deployment_receipt(receipt, artifact, state["version"], state["status"])
