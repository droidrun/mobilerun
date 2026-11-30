"""Apply a journaled workflow cutover in dependency order."""

from .. import clients
from ..documents import equivalent_document, same_json
from ..errors import SandboxDeploymentConflict
from ..flows import (
    check_activation_webhook,
    delete_verified,
    get_flow,
    require_unshared,
    valid_id,
)
from ..helpers.deployment import deployment_receipt
from ..models import JSON, DeploymentReceipt
from ..receipts import stage_key
from .journal import CutoverJournal
from .recovery import CutoverRecovery


class CutoverExecutor:
    """Apply, verify and finalize each stage before advancing the journal."""

    @classmethod
    async def execute(cls, journal: CutoverJournal) -> DeploymentReceipt:
        state, receipt = journal.state, journal.receipt
        desired = state["desired"]

        payloads = state.get("action_payloads")
        if not isinstance(payloads, list) or len(payloads) != len(desired["steps"]):
            raise SandboxDeploymentConflict(
                "Cannot safely resume cutover without journaled action payloads",
                receipt=receipt,
            )
        activated = "enable" in state["done"]
        try:
            if not activated:
                await cls._confirm_shutdown(journal)
            await cls._create_actions(journal, payloads)
            await cls._switch_bindings(journal)
            await cls._verify_and_activate(journal, activated)
            await cls._retire_actions(journal)
            journal.receipt = journal.store.record_ids(
                journal.receipt,
                action_ids=tuple(state["new_ids"]),
                digest=journal.artifact.digest,
            )
            journal.store.write_yaml(desired)
            state["complete"] = True
            journal.save()
            warnings = (
                () if state["enabled"] else ("Flow remains disabled (enabled=False)",)
            )
            return deployment_receipt(
                journal.receipt, journal.artifact, state["version"], "pushed", warnings
            )
        except Exception as exc:
            await CutoverRecovery.fail(journal, exc)

    @staticmethod
    async def _confirm_shutdown(journal: CutoverJournal) -> None:
        store, artifact, mode = journal.store, journal.artifact, journal.mode
        state, receipt = journal.state, journal.receipt
        flow_id = valid_id(receipt.flow_id)
        # Re-prove shutdown, including after an uncertain enable. Once enable
        # is confirmed, retries only verify the live flow and retire old actions.
        key = stage_key(store.scope, receipt.name, artifact.digest, "disable")
        journal.receipt = store.record_stage(journal.receipt, "disable", key)
        await clients.disable_flow(flow_id, billing=mode)
        if (await get_flow(flow_id, mode))["enabled"] is not False:
            raise ValueError("Shutdown not confirmed")
        if "disable" not in state["done"]:
            state["done"].append("disable")
            journal.save()

    @staticmethod
    async def _create_actions(journal: CutoverJournal, payloads: list[JSON]) -> None:
        state, store, mode = journal.state, journal.store, journal.mode
        for index, payload in enumerate(payloads):
            stage = f"create:{index}"
            if stage in state["done"]:
                continue
            key = journal.intent(stage)
            action = await clients.create_action(
                payload,
                key,
                billing=mode,
            )
            action_id = valid_id(action.get("id"))
            state["new_ids"].append(action_id)
            journal.receipt = store.record_ids(
                journal.receipt,
                action_ids=tuple(
                    dict.fromkeys([*journal.receipt.action_ids, action_id])
                ),
            )
            journal.done(stage)

    @staticmethod
    async def _switch_bindings(journal: CutoverJournal) -> None:
        state, mode = journal.state, journal.mode
        flow_id = valid_id(journal.receipt.flow_id)
        desired = state["desired"]

        delivery = desired.get("settings", {}).get("delivery")
        delivery_changed = not same_json(
            state["before"].get("settings", {}).get("delivery"), delivery
        )

        async def update_delivery() -> None:
            if delivery_changed and "delivery" not in state["done"]:
                key = journal.intent("delivery")
                await clients.update_flow_delivery(flow_id, delivery, key, billing=mode)
                journal.done("delivery")

        # The service permits uploads without delivery, but not the reverse.
        if delivery is None:
            await update_delivery()
        if "replace" not in state["done"]:
            if (await get_flow(flow_id, mode))["enabled"] is not False:
                raise ValueError("Shutdown no longer confirmed")
            await check_activation_webhook(desired, journal.receipt, mode)
            key = journal.intent("replace")
            refs: list[JSON] = [
                {"action_id": a, "position": i, "key": desired["steps"][i]["id"]}
                for i, a in enumerate(state["new_ids"])
            ]
            await clients.replace_flow_actions(flow_id, refs, key, billing=mode)
            journal.done("replace")
        if (
            not same_json(state["before"]["on"], desired["on"])
            and "trigger" not in state["done"]
        ):
            await require_unshared(journal.receipt, mode)
            on = desired["on"]
            params = dict(
                activation="custom",
                custom_payload_schema=on.get("custom", {}).get("inputs"),
                schedule_rule=None,
                timezone=None,
            )
            if "schedule" in on:
                params.update(
                    activation="schedule",
                    schedule_rule=dict(type="cron", expression=on["schedule"]["cron"]),
                    timezone=on["schedule"]["timezone"],
                )
            key = journal.intent("trigger")
            await clients.update_trigger(
                valid_id(journal.receipt.trigger_id), params, key, billing=mode
            )
            journal.done("trigger")
        if (
            not same_json(
                state["before"].get("devices", []), desired.get("devices", [])
            )
            and "devices" not in state["done"]
        ):
            key = journal.intent("devices")
            await clients.update_flow_devices(
                flow_id, desired.get("devices", []), key, billing=mode
            )
            journal.done("devices")
        if delivery is not None:
            await update_delivery()

    @staticmethod
    async def _verify_and_activate(journal: CutoverJournal, activated: bool) -> None:
        state, mode = journal.state, journal.mode
        flow_id = valid_id(journal.receipt.flow_id)
        desired = state["desired"]
        if not activated:
            journal.intent("verify")
        await require_unshared(journal.receipt, mode)
        expected_enabled = state["enabled"] if activated else False
        if (await get_flow(flow_id, mode))[
            "enabled"
        ] is not expected_enabled or not equivalent_document(
            await clients.get_document(flow_id, billing=mode), desired
        ):
            raise ValueError("Cutover verification failed")
        verified = tuple(
            a.get("actionId") for a in await clients.list_actions(flow_id, billing=mode)
        )
        if verified != tuple(state["new_ids"]):
            raise ValueError("Cutover bindings changed")
        if not activated:
            journal.done("verify")
        if state["enabled"] and not activated:
            await check_activation_webhook(desired, journal.receipt, mode)
            journal.intent("enable")
            await clients.enable_flow(flow_id, billing=mode)
            if (await get_flow(flow_id, mode))["enabled"] is not True:
                raise ValueError("Enable not confirmed")
            journal.done("enable")

    @staticmethod
    async def _retire_actions(journal: CutoverJournal) -> None:
        state, mode = journal.state, journal.mode
        unresolved = []
        retire_ids: list[str] = (
            state["retire_ids"] if "retire_ids" in state else state["old_ids"]
        )
        for action_id in retire_ids:
            stage = "delete:" + action_id
            if stage in state["done"]:
                continue
            try:
                journal.intent(stage)
                await require_unshared(journal.receipt, mode)
                await delete_verified(clients.delete_action(action_id, billing=mode))
                journal.done(stage)
            except Exception:
                unresolved.append(action_id)
        if unresolved:
            raise ValueError("Old actions unresolved")
