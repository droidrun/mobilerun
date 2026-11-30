"""First deploy, redeploy and their recovery."""

from pathlib import Path

from mobilerun.models.billing import Billing

from . import clients
from .billing import require_paid, resolve_billing
from .deployments.executor import CutoverExecutor
from .deployments.initial import InitialDeployment
from .deployments.planner import CutoverPlanner
from .documents import (
    build_document,
    equivalent_document,
    has_ref,
    same_json,
)
from .errors import (
    SandboxDeclarationError,
    SandboxDeploymentConflict,
)
from .flows import (
    owned_remote,
    remote_request,
    valid_id,
)
from .helpers.declaration_values import validate_device
from .helpers.deployment import wait_ready
from .models import Artifact, DeploymentReceipt, OwnershipReceipt
from .packaging import package, verify_scheduled_artifact
from .receipts import (
    ReceiptStore,
    checkpoint,
    current_scope,
    pending_initial,
)
from .settings import get_sandbox_settings


async def deploy_file(
    path: Path,
    *,
    device: str | None = None,
    device_free: bool = False,
    billing: Billing | str | None = None,
    artifact: Artifact | None = None,
) -> DeploymentReceipt:
    """Deploy a new function and optionally stage a first owned flow."""
    validate_device(device)
    mode = resolve_billing(billing)
    require_paid(billing=mode)
    if artifact is None:
        artifact = package(path)
    elif artifact.declaration.schedule is not None:
        verify_scheduled_artifact(artifact)
    decl = artifact.declaration
    if device is not None and device_free:
        raise SandboxDeclarationError("Choose a device or device-free, not both")
    selected = None if device_free else device if device is not None else decl.device
    if decl.schedule is not None and selected is None and not device_free:
        raise SandboxDeclarationError(
            "Select a device or explicitly choose device-free"
        )
    # Validate declaration before any cloud calls or local writes.
    preview_document = build_document(
        artifact,
        "placeholder",
        1,
        device=selected,
    )
    if decl.has_endpoint and has_ref(artifact.input_schema):
        raise SandboxDeclarationError("Endpoint schema contains unsupported $ref")
    scope = current_scope()
    store = ReceiptStore(scope, decl.name)
    first = InitialDeployment(store, artifact, selected, mode)
    with store.lock():
        receipt = store.read()
        initial = pending_initial(receipt) if receipt else None
        if initial and initial.get("creation_resolved"):
            raise SandboxDeploymentConflict(
                "Finish sandbox cleanup before deploying", receipt=receipt
            )
        matches = [
            f
            for f in await clients.list_functions(billing=mode)
            if f.get("name") == decl.name
        ]
        if len(matches) > 1:
            raise SandboxDeploymentConflict(
                "Multiple sandbox functions match", receipt=receipt
            )
        found = matches[0] if matches else None
        if (
            found is not None
            and (receipt is None or receipt.function_id != found.get("id"))
            and not (
                initial and initial["function_pending"] and receipt.function_id is None
            )
        ):
            raise SandboxDeploymentConflict(
                "Sandbox function is not owned", receipt=receipt
            )
        flow_name = decl.name + get_sandbox_settings().MOBILERUN_SANDBOX_FLOW_SUFFIX
        all_flows = await clients.list_flows(billing=mode)
        flows = [f for f in all_flows if f.get("name") == flow_name]
        if initial and receipt is not None:
            if "preview_document" in initial:
                matches_document = same_json(
                    initial["preview_document"], preview_document
                )
            elif (
                initial.get("document") is not None
                and receipt.function_id
                and initial.get("version")
            ):
                matches_document = same_json(
                    initial["document"],
                    build_document(
                        artifact,
                        receipt.function_id,
                        initial["version"],
                        device=selected,
                    ),
                )
            else:
                if (
                    initial["function_pending"]
                    and receipt.function_id is None
                    and not initial["flow_pending"]
                    and not (
                        receipt.flow_id or receipt.trigger_id or receipt.action_ids
                    )
                ):
                    if initial["digest"] != artifact.digest:
                        raise SandboxDeploymentConflict(
                            "Retry with the original sandbox source to recover the function ID before cleanup",
                            receipt=receipt,
                        )
                    receipt = await first.create_function(receipt, initial, found)
                raise SandboxDeploymentConflict(
                    "Initial intent evidence is missing; cleanup is required before redeploying",
                    receipt=receipt,
                )
            if (
                initial["digest"] != artifact.digest
                or initial["device"] != selected
                or not matches_document
            ):
                if initial[
                    "digest"
                ] == artifact.digest or not await first.can_replace_version(
                    initial, receipt, found, flows
                ):
                    raise SandboxDeploymentConflict(
                        "Finish the original initial deployment first", receipt=receipt
                    )
                # No flow staging began. Replace only this confirmed terminal version.
                initial.update(
                    digest=artifact.digest,
                    device=selected,
                    preview_document=preview_document,
                    version=None,
                    replacing_rejected=True,
                )
                receipt = checkpoint(store, receipt, initial)
            if initial.get("activation_pending"):
                receipt, flow = await owned_remote(store, mode, activating=False)
                actual = await remote_request(
                    clients.get_document(flow["id"], billing=mode)
                )
                function_id = valid_id(receipt.function_id)
                desired = build_document(
                    artifact,
                    function_id,
                    initial["version"],
                    device=selected,
                )
                if (
                    desired is None
                    or not same_json(desired, initial["document"])
                    or not equivalent_document(actual, desired)
                ):
                    raise SandboxDeploymentConflict(
                        "Initial staging intent changed", receipt=receipt
                    )
                await wait_ready(function_id, initial["version"], mode, receipt)
                return await first.finish_activation(
                    receipt, initial, flow.get("enabled")
                )
            if flows and not initial["flow_pending"]:
                raise SandboxDeploymentConflict(
                    "Sandbox flow is not owned", receipt=receipt
                )
            return await first.deploy(receipt, found, flows)
        if receipt and receipt.flow_id:
            plan = await CutoverPlanner(store, artifact, selected, mode).plan(
                receipt, found, all_flows
            )
            if isinstance(plan, DeploymentReceipt):
                return plan
            return await CutoverExecutor.execute(plan)
        if flows:
            raise SandboxDeploymentConflict(
                "Sandbox flow is not owned", receipt=receipt
            )
        if receipt is None:
            receipt = OwnershipReceipt(
                scope.origin,
                scope.account_id,
                decl.name,
                None,
                None,
                None,
                (),
                None,
                (),
            )
        return await first.deploy(receipt, found, flows)
