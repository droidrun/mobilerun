"""Leave an interrupted cutover in a recoverable, receipt-proven state."""

from typing import NoReturn

from .. import clients
from ..documents import equivalent_document
from ..errors import SandboxDeploymentError, WebhookBindingError
from ..flows import check_activation_webhook, get_flow, require_unshared, valid_id
from ..receipts import stage_key
from .journal import CutoverJournal


class CutoverRecovery:
    """Restore verified old bindings or keep an incomplete cutover stopped."""

    @staticmethod
    async def fail(journal: CutoverJournal, exc: Exception) -> NoReturn:
        store, artifact, mode = journal.store, journal.artifact, journal.mode
        state, receipt = journal.state, journal.receipt
        flow_id = valid_id(receipt.flow_id)
        # Confirmed activation must not be undone by a cleanup failure.
        try:
            restore_old = (
                isinstance(exc, WebhookBindingError)
                and state["enabled"]
                and not {"replace", "delivery"}.intersection(state["done"])
                and state.get("pending") not in ("replace", "delivery")
            )
            if restore_old:
                # Only definitions were created; no live binding or settings changed.
                await require_unshared(receipt, mode)
                current = await clients.get_document(flow_id, billing=mode)
                current_ids = [
                    row.get("actionId")
                    for row in await clients.list_actions(flow_id, billing=mode)
                ]
                if current_ids != state["old_ids"] or not equivalent_document(
                    current, state["before"]
                ):
                    raise ValueError("Previous workflow state changed")
                await check_activation_webhook(state["before"], receipt, mode)
                key = stage_key(
                    store.scope, receipt.name, artifact.digest, "restore:enable"
                )
                journal.receipt = store.record_stage(receipt, "restore:enable", key)
                await clients.enable_flow(flow_id, billing=mode)
            elif "enable" not in state["done"]:
                key = stage_key(
                    store.scope, receipt.name, artifact.digest, "failure:shutdown"
                )
                journal.receipt = store.record_stage(receipt, "failure:shutdown", key)
                await clients.disable_flow(flow_id, billing=mode)
        except Exception:
            pass
        try:
            enabled = (await get_flow(flow_id, mode))["enabled"]
        except Exception:
            enabled = "uncertain"
        state["warning"] = f"Cutover incomplete; flow enabled={enabled}"
        if isinstance(exc, WebhookBindingError):
            state["webhook_unusable"] = True
            state[
                "warning"
            ] += f". {exc}. Redeploy with a usable endpoint ID or remove webhook=."
        journal.save()
        raise SandboxDeploymentError(
            state["warning"], receipt=journal.receipt
        ) from None
