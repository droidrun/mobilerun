"""Sandbox actions transport."""

from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing

from ..models import JSON
from .helpers.transport import (
    collect_pages,
    json_data,
    json_record,
    sdk_context,
    workflow_parameters,
)


class WorkflowActionTransport:
    """Cloud operations for this sandbox resource."""

    _FIELDS = {"catalog_entry_id", "name", "description", "params"}

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def list_action_definitions(
        *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> list[JSON]:
        """List every account action, including definitions unattached to a flow."""
        async with sdk_context(billing, client, "List action definitions") as sdk:
            return [
                json_record(item)
                for item in await collect_pages(sdk.workflows.actions.list)
            ]

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def create_action(
        params: JSON,
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Create a workflow action from SDK fields."""
        params = workflow_parameters(params, WorkflowActionTransport._FIELDS)
        async with sdk_context(billing, client, "Create action") as sdk:
            return json_data(
                await sdk.workflows.actions.create(
                    **params,
                    idempotency_key=idempotency_key,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def delete_action(
        action_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> None:
        """Delete a workflow action."""
        async with sdk_context(billing, client, "Delete action") as sdk:
            await sdk.workflows.actions.delete(
                action_id,
            )
