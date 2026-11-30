"""Sandbox functions transport."""

from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing

from ..models import JSON
from .helpers.transport import (
    collect_pages,
    json_data,
    json_record,
    record_field,
    sdk_context,
    unwrap,
)


class FunctionTransport:
    """Cloud operations for this sandbox resource."""

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def list_functions(
        *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> list[JSON]:
        """List all functions as JSON-compatible records."""
        async with sdk_context(billing, client) as sdk:
            return [
                json_record(item)
                for item in await collect_pages(
                    sdk.compute.functions.list, omit_none=True
                )
            ]

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def list_versions(
        function_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> list[JSON]:
        """List all extant versions of a function."""
        async with sdk_context(billing, client) as sdk:
            return [
                json_record(item)
                for item in await collect_pages(
                    sdk.compute.functions.versions.list, function_id, omit_none=True
                )
            ]

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def get_version(
        function_id: str,
        version: int,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Retrieve a function version."""
        async with sdk_context(billing, client) as sdk:
            return json_data(
                await sdk.compute.functions.versions.retrieve(
                    version, function_id=function_id
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def get_source(
        function_id: str,
        version: int,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> str:
        """Retrieve the source of a function version."""
        async with sdk_context(billing, client) as sdk:
            return record_field(
                unwrap(
                    await sdk.compute.functions.source(function_id, version=version)
                ),
                "source",
                "source",
            )

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def create_function(
        name: str,
        source: str,
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Create a function and its initial version."""
        async with sdk_context(billing, client) as sdk:
            return json_data(
                await sdk.compute.functions.create(
                    name=name, source=source, idempotency_key=idempotency_key
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.PAID)
    async def create_version(
        function_id: str,
        source: str,
        idempotency_key: str,
        *,
        billing: Billing,
        client: AsyncMobilerun | None = None,
    ) -> JSON:
        """Create a version of a function."""
        async with sdk_context(billing, client) as sdk:
            return json_data(
                await sdk.compute.functions.versions.create(
                    function_id, source=source, idempotency_key=idempotency_key
                )
            )

    @staticmethod
    @BillingPolicy.guard(Billing.NO_COMMERCE)
    async def delete_function(
        function_id: str, *, billing: Billing, client: AsyncMobilerun | None = None
    ) -> None:
        """Delete a function."""
        async with sdk_context(billing, client) as sdk:
            await sdk.compute.functions.delete(function_id)
