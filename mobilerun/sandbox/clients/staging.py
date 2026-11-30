"""Sandbox staging transport."""

from dataclasses import dataclass
from typing import cast

import httpx
from mobilerun_sdk import APIError, AsyncMobilerun
from mobilerun_sdk.types.workflows.action_create_params import ActionCreateParams
from mobilerun_sdk.types.workflows.flow_create_params import (
    Action,
    Delivery,
    FlowCreateParams,
)
from mobilerun_sdk.types.workflows.trigger_create_params import TriggerCreateParams

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.clients.cloud.errors import CloudErrorMapper
from mobilerun.models.billing import Billing

from ..errors import FlowCapabilityError, FlowStagingError
from ..models import FILE_UPLOAD_USES, JSON
from .helpers.transport import collect_pages, record_field, sdk_context, unwrap


@dataclass(frozen=True)
class _StagedStep:
    key: str
    uses: str
    name: str
    params: dict[str, object]


@dataclass(frozen=True)
class _StagedDocument:
    trigger: TriggerCreateParams
    steps: list[_StagedStep]
    delivery: Delivery | None
    device_ids: list[str] | None


class WorkflowStagingTransport:
    """Cloud operations for this sandbox resource."""

    @staticmethod
    async def _catalog_entry_id(sdk: AsyncMobilerun, step_name: str) -> str:
        """Resolve the unique catalog entry for step_name: workflow actions are created by ID."""
        entries = await collect_pages(sdk.workflows.action_catalog.list)
        matches = [
            record_field(item, "id", "id")
            for item in entries
            if (item.get("stepName") if isinstance(item, dict) else item.step_name)
            == step_name
        ]
        if len(matches) != 1:
            label = (
                step_name
                if step_name in ("functions.run", "webhooks.send", FILE_UPLOAD_USES)
                else "sandbox step"
            )
            count = "no entries" if not matches else "more than one entry"
            message = f"Workflow action catalog: found {count} for {label}"
            error = FlowCapabilityError(
                message, operation=message, code="request_failed"
            )
            error.value_safe = True  # Both interpolated labels are allowlisted above.
            raise error
        return matches[0]

    @staticmethod
    def _document(document: JSON) -> _StagedDocument:
        """Validate the supported playground document before any SDK calls."""
        try:
            if not (
                set(document)
                <= {"version", "name", "on", "settings", "steps", "devices"}
            ):
                raise ValueError
            if not (document["version"] == 1 and isinstance(document["name"], str)):
                raise ValueError
            settings = document.get("settings", {})
            if not (
                isinstance(settings, dict)
                and settings.keys() <= {"recording", "delivery"}
                and settings.get("recording", {"mode": "off"}) == {"mode": "off"}
            ):
                raise ValueError
            delivery: Delivery | None = None
            if "delivery" in settings:
                raw_delivery = settings["delivery"]
                if not (
                    isinstance(raw_delivery, dict)
                    and raw_delivery.keys() == {"destination", "folder"}
                    and raw_delivery["destination"] == "mobilerun"
                    and isinstance(raw_delivery["folder"], str)
                    and raw_delivery["folder"].startswith("/")
                ):
                    raise ValueError
                delivery = {
                    "destination": "mobilerun",
                    "folder": raw_delivery["folder"],
                }
            on = document["on"]
            if not (isinstance(on, dict) and len(on) == 1):
                raise ValueError
            trigger: TriggerCreateParams
            if "custom" in on:
                custom = on["custom"]
                if not (isinstance(custom, dict) and set(custom) <= {"inputs"}):
                    raise ValueError
                trigger = {"name": document["name"], "activation": "custom"}
                if "inputs" in custom:
                    if not (isinstance(custom["inputs"], dict)):
                        raise ValueError
                    trigger["custom_payload_schema"] = custom["inputs"]
            else:
                schedule = on["schedule"]
                if not (
                    isinstance(schedule, dict) and set(schedule) == {"cron", "timezone"}
                ):
                    raise ValueError
                if not (all(isinstance(schedule[k], str) for k in schedule)):
                    raise ValueError
                trigger = {
                    "name": document["name"],
                    "activation": "schedule",
                    "schedule_rule": {"type": "cron", "expression": schedule["cron"]},
                    "timezone": schedule["timezone"],
                }
            raw_steps = document["steps"]
            if not (isinstance(raw_steps, list) and raw_steps):
                raise ValueError
            steps: list[_StagedStep] = []
            for step in raw_steps:
                if not (
                    isinstance(step, dict)
                    and set(step) == {"id", "name", "uses", "with"}
                ):
                    raise ValueError
                if not (
                    step["uses"] in ("functions.run", "webhooks.send", FILE_UPLOAD_USES)
                    and isinstance(step["with"], dict)
                ):
                    raise ValueError
                if not (isinstance(step["id"], str) and isinstance(step["name"], str)):
                    raise ValueError
                steps.append(
                    _StagedStep(
                        key=step["id"],
                        uses=step["uses"],
                        name=step["name"],
                        params=step["with"],
                    )
                )
            device_ids = None
            if "devices" in document:
                if not (
                    isinstance(document["devices"], list)
                    and all(isinstance(d, str) for d in document["devices"])
                ):
                    raise ValueError
                device_ids = document["devices"]
            return _StagedDocument(
                trigger=trigger, steps=steps, delivery=delivery, device_ids=device_ids
            )
        except (ValueError, KeyError, TypeError):
            raise FlowCapabilityError(
                operation="Stage flow", code="request_failed"
            ) from None

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def prepare_action_payloads(
        document: JSON, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> list[JSON]:
        """Resolve the exact SDK action bodies before the staging intent is journaled."""
        staged = WorkflowStagingTransport._document(document)
        async with sdk_context(billing, client, "Resolve sandbox actions") as sdk:
            catalog = {
                uses: await WorkflowStagingTransport._catalog_entry_id(sdk, uses)
                for uses in dict.fromkeys(step.uses for step in staged.steps)
            }
        requests: list[ActionCreateParams] = [
            {
                "catalog_entry_id": catalog[step.uses],
                "name": step.name,
                "params": step.params,
            }
            for step in staged.steps
        ]
        return [dict(request) for request in requests]

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def create_document(
        document: JSON,
        idempotency_key: str,
        *,
        action_payloads: list[JSON] | None = None,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Create supported inline workflow resources and verify disabled staging."""
        staged = WorkflowStagingTransport._document(document)
        trigger_id = None
        action_ids: list[str] = []
        flow_id = None
        async with sdk_context(billing, client, "Cloud workflow request") as sdk:
            try:
                if action_payloads is None:
                    action_payloads = (
                        await WorkflowStagingTransport.prepare_action_payloads(
                            document, billing=billing, client=sdk
                        )
                    )
                if len(action_payloads) != len(staged.steps):
                    raise ValueError("Incomplete action payloads")
                trigger_id = record_field(
                    unwrap(
                        await sdk.workflows.triggers.create(
                            **staged.trigger,
                            idempotency_key=idempotency_key + ":trigger",
                        )
                    ),
                    "id",
                    "id",
                )
                refs: list[Action] = []
                for position, step in enumerate(staged.steps):
                    # Recovered requests were journaled as JSON before staging.
                    payload = cast(ActionCreateParams, action_payloads[position])
                    action = unwrap(
                        await sdk.workflows.actions.create(
                            **payload,
                            idempotency_key=idempotency_key + f":action:{position}",
                        )
                    )
                    action_id = record_field(action, "id", "id")
                    action_ids.append(action_id)
                    refs.append(
                        {
                            "action_id": action_id,
                            "position": position,
                            "key": step.key,
                        }
                    )
                flow: FlowCreateParams = {
                    "name": staged.trigger["name"],
                    "trigger_id": trigger_id,
                    "actions": refs,
                    "enabled": False,
                    "recording_enabled": False,
                }
                if staged.delivery is not None:
                    flow["delivery"] = staged.delivery
                if staged.device_ids is not None:
                    flow["device_ids"] = staged.device_ids
                flow_id = record_field(
                    unwrap(
                        await sdk.workflows.flows.create(
                            **flow,
                            idempotency_key=idempotency_key + ":flow",
                        )
                    ),
                    "id",
                    "id",
                )
                verified = unwrap(await sdk.workflows.flows.retrieve(flow_id))
                if record_field(verified, "enabled", "enabled") is not False:
                    raise FlowStagingError(trigger_id, action_ids, flow_id)
                return {
                    "flowId": flow_id,
                    "triggerId": trigger_id,
                    "actionIds": action_ids,
                }
            except (APIError, httpx.HTTPError) as exc:
                if trigger_id is not None:
                    raise FlowStagingError(trigger_id, action_ids, flow_id) from None
                raise CloudErrorMapper.from_exception(exc, "Stage flow") from None
            except (KeyError, TypeError, ValueError):
                raise FlowStagingError(trigger_id, action_ids, flow_id) from None
