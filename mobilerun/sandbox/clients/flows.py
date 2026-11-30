"""Sandbox flows transport."""

from typing import cast

from mobilerun_sdk import AsyncMobilerun
from mobilerun_sdk.types.workflows.flow_update_params import Delivery
from mobilerun_sdk.types.workflows.flows.action_replace_params import Action

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing

from ..models import JSON
from .helpers.transport import collect_pages, json_data, json_record, sdk_context


class WorkflowTransport:
    """Cloud operations for this sandbox resource."""

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def disable_flow(
        flow_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> JSON:
        """Disable a flow without activating it."""
        async with sdk_context(billing, client, "Disable flow") as sdk:
            return json_data(await sdk.workflows.flows.update(flow_id, enabled=False))

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def enable_flow(
        flow_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> JSON:
        """Enable a flow."""
        async with sdk_context(billing, client, "Enable flow") as sdk:
            return json_data(await sdk.workflows.flows.update(flow_id, enabled=True))

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def list_flows(
        *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> list[JSON]:
        """List all workflows."""
        async with sdk_context(billing, client, "List flows") as sdk:
            return [
                json_record(item)
                for item in await collect_pages(sdk.workflows.flows.list)
            ]

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def get_document(
        flow_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> JSON:
        """Retrieve a workflow document."""
        async with sdk_context(billing, client, "Get flow document") as sdk:
            return json_data(
                await sdk.workflows.flows.retrieve_document(
                    flow_id,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def list_actions(
        flow_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> list[JSON]:
        """List actions attached to a workflow."""
        async with sdk_context(billing, client, "List flow actions") as sdk:
            return json_data(
                await sdk.workflows.flows.actions.list(
                    flow_id,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def validate_document(
        document: JSON, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> JSON:
        """Validate a workflow document using the SDK."""
        async with sdk_context(billing, client, "Validate flow document") as sdk:
            return json_data(
                await sdk.workflows.flows.validate_document(
                    document=document,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def replace_flow_actions(
        flow_id: str,
        actions: list[JSON],
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> list[JSON]:
        """Replace a flow's action references."""
        async with sdk_context(billing, client, "Replace flow actions") as sdk:
            return json_data(
                await sdk.workflows.flows.actions.replace(
                    flow_id,
                    actions=cast(list[Action], actions),
                    idempotency_key=idempotency_key,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def update_flow_devices(
        flow_id: str,
        device_ids: list[str],
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Update a workflow's devices; an empty list makes it device-free."""
        async with sdk_context(billing, client, "Update flow devices") as sdk:
            return json_data(
                await sdk.workflows.flows.update(
                    flow_id,
                    device_ids=device_ids,
                    idempotency_key=idempotency_key,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def update_flow_delivery(
        flow_id: str,
        delivery: JSON | None,
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Set or clear the workflow's delivery settings."""
        async with sdk_context(billing, client, "Update flow delivery") as sdk:
            return json_data(
                await sdk.workflows.flows.update(
                    flow_id,
                    delivery=cast(Delivery | None, delivery),
                    idempotency_key=idempotency_key,
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def delete_flow(
        flow_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> None:
        """Delete a workflow."""
        async with sdk_context(billing, client, "Delete flow") as sdk:
            await sdk.workflows.flows.delete(flow_id)
