"""Prove ownership and prepare a new or resumed workflow cutover."""

import copy

from mobilerun.models.billing import Billing

from .. import clients
from ..documents import (
    build_document,
    equivalent_document,
    has_authored_steps,
    same_json,
    without_webhook,
)
from ..errors import SandboxDeploymentConflict, SandboxDeploymentError
from ..flows import (
    check_activation_webhook,
    check_webhook,
    get_flow,
    pinned_version,
    require_unshared,
    valid_id,
    valid_version,
)
from ..helpers.deployment import deployment_receipt, wait_ready
from ..models import JSON, Artifact, CutoverState, DeploymentReceipt, OwnershipReceipt
from ..receipts import (
    ReceiptStore,
    checkpoint,
    pending_cutover,
    read_authored_document,
    require_current_cutover_receipt,
    stage_key,
)
from ..settings import get_sandbox_settings
from .journal import CutoverJournal


class CutoverPlanner:
    """Verify the observed deployment before planning any changes to the live flow."""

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

    async def plan(
        self, receipt: OwnershipReceipt, found: JSON | None, all_flows: list[JSON]
    ) -> CutoverJournal | DeploymentReceipt:
        mode = self.mode
        state = pending_cutover(receipt)
        require_current_cutover_receipt(state, receipt)
        if not found or not receipt.trigger_id or not receipt.action_ids:
            raise SandboxDeploymentConflict(
                "Sandbox ownership is incomplete", receipt=receipt
            )
        valid_id(receipt.function_id)
        flow_id = valid_id(receipt.flow_id)
        valid_id(receipt.trigger_id)
        for action_id in receipt.action_ids:
            valid_id(action_id)
        flow = await get_flow(flow_id, mode)
        expected_name = (
            receipt.name + get_sandbox_settings().MOBILERUN_SANDBOX_FLOW_SUFFIX
        )
        if (
            flow.get("name") != expected_name
            or sum(f.get("name") == expected_name for f in all_flows) != 1
        ):
            raise SandboxDeploymentConflict(
                "Sandbox flow ownership mismatch", receipt=receipt
            )
        await require_unshared(receipt, mode)
        bindings = tuple(
            valid_id(a.get("actionId"))
            for a in await clients.list_actions(flow_id, billing=mode)
        )
        allowed = (
            [tuple(state["old_ids"]), tuple(state["new_ids"])]
            if state
            else [receipt.action_ids]
        )
        if bindings not in allowed:
            raise SandboxDeploymentConflict(
                "Sandbox action bindings changed", receipt=receipt
            )
        actual = await clients.get_document(flow_id, billing=mode)

        if state is not None:
            return await self._resume(receipt, state, actual, bindings)
        return await self._fresh(receipt, found, flow, actual, bindings)

    async def _resume(
        self,
        receipt: OwnershipReceipt,
        state: CutoverState,
        actual: JSON,
        bindings: tuple[str, ...],
    ) -> CutoverJournal:
        store, artifact, selected, mode = (
            self.store,
            self.artifact,
            self.selected,
            self.mode,
        )
        function_id = valid_id(receipt.function_id)
        requested = build_document(
            artifact, function_id, state["version"], device=selected
        )
        desired_changed = not same_json(requested, state["desired"])
        retarget = (
            state.get("webhook_unusable")
            and desired_changed
            and requested is not None
            and same_json(without_webhook(requested), without_webhook(state["desired"]))
        )
        if (
            state["digest"] != artifact.digest
            or state["device"] != selected
            or (desired_changed and not retarget)
        ):
            raise SandboxDeploymentConflict(
                "Finish the pending sandbox deployment first", receipt=receipt
            )
        expected = copy.deepcopy(state["before"])
        # Only the stage in flight may have either its old or new remote value.
        candidates = [expected]
        for stage, field in (
            ("replace", "steps"),
            ("trigger", "on"),
            ("devices", "devices"),
        ):
            if stage in state["done"]:
                for candidate in candidates:
                    candidate[field] = state["desired"].get(field, [])
            elif state.get("pending") == stage:
                changed = copy.deepcopy(candidates[0])
                changed[field] = state["desired"].get(field, [])
                candidates.append(changed)
        delivery_candidates = []
        if "delivery" in state["done"]:
            delivery_candidates = candidates
        elif state.get("pending") == "delivery":
            delivery_candidates = [copy.deepcopy(candidates[0])]
            candidates.extend(delivery_candidates)
        for candidate in delivery_candidates:
            settings = candidate.setdefault("settings", {})
            if delivery := state["desired"].get("settings", {}).get("delivery"):
                settings["delivery"] = delivery
            else:
                settings.pop("delivery", None)
        if not any(equivalent_document(actual, c) for c in candidates):
            raise SandboxDeploymentConflict(
                "Sandbox remote state diverged", receipt=receipt
            )
        version = state["version"]
        await wait_ready(function_id, version, mode, receipt)
        if retarget and requested is not None:
            await check_activation_webhook(requested, receipt, mode)
            if (await clients.validate_document(requested, billing=mode)).get(
                "valid"
            ) is not True:
                raise SandboxDeploymentError(
                    "Sandbox flow validation failed", receipt=receipt
                )
            # The observed document is a verified cutover state, not new ownership.
            # Keep every known action until the replacement is confirmed active.
            state.update(
                {
                    "before": actual,
                    "desired": requested,
                    "action_payloads": await clients.prepare_action_payloads(
                        requested, billing=mode
                    ),
                    "old_ids": list(bindings),
                    "retire_ids": list(receipt.action_ids),
                    "new_ids": [],
                    "done": [],
                    "pending": None,
                    "webhook_unusable": False,
                    "retarget_generation": len(receipt.stages),
                }
            )
            receipt = checkpoint(store, receipt, state)
        return CutoverJournal(store, receipt, artifact, mode, state)

    async def _fresh(
        self,
        receipt: OwnershipReceipt,
        found: JSON,
        flow: JSON,
        actual: JSON,
        bindings: tuple[str, ...],
    ) -> CutoverJournal | DeploymentReceipt:
        store, artifact, selected, mode = (
            self.store,
            self.artifact,
            self.selected,
            self.mode,
        )
        function_id = valid_id(receipt.function_id)
        has_yaml = store.yaml_path.exists()
        authored = read_authored_document(store, receipt)
        if has_yaml or authored is not None:
            if (
                not isinstance(authored, dict)
                or (not has_yaml and not has_authored_steps(authored))
                or not equivalent_document(actual, authored)
            ):
                raise SandboxDeploymentConflict(
                    "Sandbox remote document changed", receipt=receipt
                )
        pinned = pinned_version(function_id, actual, for_redeploy=True)
        version = pinned
        source = await clients.get_source(function_id, version, billing=mode)
        if source != artifact.source:
            version = valid_version((found.get("latestVersion") or {}).get("version"))
            if version != pinned:
                source = await clients.get_source(function_id, version, billing=mode)
        if source == artifact.source:
            await wait_ready(function_id, version, mode, receipt)
        await check_webhook(artifact.declaration.webhook, receipt, mode)
        desired = build_document(
            artifact,
            function_id,
            version,
            device=selected,
        )
        if desired is None:
            raise SandboxDeploymentConflict(
                "Remove the owned flow explicitly first", receipt=receipt
            )
        if source == artifact.source and equivalent_document(actual, desired):
            if artifact.declaration.webhook and not store.yaml_path.exists():
                store.write_yaml(desired)
            return deployment_receipt(receipt, artifact, version, "unchanged")
        if authored is None:
            raise SandboxDeploymentConflict(
                "Sandbox authored document evidence is missing", receipt=receipt
            )
        if source != artifact.source:
            key = stage_key(
                store.scope,
                receipt.name,
                artifact.digest,
                f"version:create:{function_id}:{pinned}:{','.join(bindings)}",
            )
            receipt = store.record_stage(receipt, "version:create", key)
            result = await clients.create_version(
                function_id, artifact.source, key, billing=mode
            )
            version = valid_version(result.get("version"))
            await wait_ready(function_id, version, mode, receipt)
            desired = build_document(
                artifact,
                function_id,
                version,
                device=selected,
            )
        assert desired is not None
        if (await clients.validate_document(desired, billing=mode)).get(
            "valid"
        ) is not True:
            raise SandboxDeploymentError(
                "Sandbox flow validation failed", receipt=receipt
            )
        state = CutoverState(
            stage="cutover",
            digest=artifact.digest,
            device=selected,
            version=version,
            before=actual,
            desired=desired,
            action_payloads=await clients.prepare_action_payloads(
                desired, billing=mode
            ),
            old_ids=list(receipt.action_ids),
            new_ids=[],
            enabled=flow["enabled"],
            done=[],
            pending=None,
            complete=False,
        )
        receipt = checkpoint(store, receipt, state)
        return CutoverJournal(store, receipt, artifact, mode, state)
