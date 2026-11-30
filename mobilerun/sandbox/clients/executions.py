"""Sandbox executions transport."""

from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing

from ..models import JSON
from .helpers.transport import collect_pages, json_data, json_record, sdk_context


class ExecutionTransport:
    """Cloud operations for this sandbox resource."""

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def list_executions(
        flow_id: str,
        *,
        invocation_id: str | None = None,
        limit: int | None = None,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> list[JSON]:
        """List newest workflow executions, optionally filtered by invocation."""
        kwargs: JSON = {
            "flow_id": flow_id,
            "order_by": "startedAt",
            "order_by_direction": "desc",
        }
        if invocation_id is not None:
            kwargs["invocation_id"] = invocation_id
        if limit is not None and limit <= 0:
            return []
        async with sdk_context(billing, client, "List executions") as sdk:
            return [
                json_record(item)
                for item in await collect_pages(
                    sdk.workflows.executions.list, limit=limit, **kwargs
                )
            ]

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def get_execution(
        execution_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> JSON:
        """Retrieve an execution."""
        async with sdk_context(billing, client, "Get execution") as sdk:
            return json_data(
                await sdk.workflows.executions.retrieve(
                    execution_id,
                )
            )
