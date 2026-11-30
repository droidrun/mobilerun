"""Sandbox triggers transport."""

from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing

from ..models import JSON
from .helpers.transport import json_data, sdk_context, workflow_parameters


class WorkflowTriggerTransport:
    """Cloud operations for this sandbox resource."""

    _FIELDS = {
        "activation",
        "name",
        "conditions",
        "custom_payload_schema",
        "description",
        "event_type",
        "payload",
        "schedule_rule",
        "timezone",
    }

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def get_trigger(
        trigger_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> JSON:
        """Retrieve a trigger."""
        async with sdk_context(billing, client, "Get trigger") as sdk:
            return json_data(
                await sdk.workflows.triggers.retrieve(
                    trigger_id,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def update_trigger(
        trigger_id: str,
        params: JSON,
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Update a workflow trigger from SDK fields."""
        params = workflow_parameters(params, WorkflowTriggerTransport._FIELDS)
        async with sdk_context(billing, client, "Update trigger") as sdk:
            return json_data(
                await sdk.workflows.triggers.update(
                    trigger_id,
                    **params,
                    idempotency_key=idempotency_key,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def fire_trigger(
        trigger_id: str,
        payload: JSON,
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Fire a custom trigger."""
        async with sdk_context(billing, client, "Fire trigger") as sdk:
            return json_data(
                await sdk.workflows.triggers.fire(
                    trigger_id,
                    payload=payload,
                    idempotency_key=idempotency_key,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def delete_trigger(
        trigger_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> None:
        """Delete a workflow trigger."""
        async with sdk_context(billing, client, "Delete trigger") as sdk:
            await sdk.workflows.triggers.delete(
                trigger_id,
            )
