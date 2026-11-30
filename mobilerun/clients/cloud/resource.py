"""Connection ownership and the SDK error boundary for account resources."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing

if TYPE_CHECKING:
    from mobilerun_sdk import AsyncMobilerun


class CloudResource:
    """Bind authorization and connection settings once; never close a borrowed SDK."""

    def __init__(
        self,
        *,
        billing: Billing | str,
        client: AsyncMobilerun | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._billing = BillingPolicy(billing)
        self._sdk = client
        self._api_key = api_key
        self._base_url = base_url

    @asynccontextmanager
    async def _client(self, billing: Billing) -> AsyncIterator[AsyncMobilerun]:
        from mobilerun.clients.cloud import client as connection

        async with (
            nullcontext(self._sdk)
            if self._sdk is not None
            else connection.cloud_client(self._api_key, self._base_url, billing=billing)
        ) as sdk:
            yield sdk

    @staticmethod
    @contextmanager
    def _errors(operation: str) -> Iterator[None]:
        import httpx
        from mobilerun_core import cloud_error_facts
        from mobilerun_sdk import APIError, APIStatusError

        from mobilerun.clients.cloud.errors import CloudErrorMapper

        try:
            yield
        except (APIError, httpx.HTTPError, httpx.InvalidURL) as exc:
            facts = cloud_error_facts(exc)
            # Core does not recognize account-only purchase codes. Retain only
            # these known values; never carry the response body into the mapper.
            if (
                facts.status_code == 409
                and isinstance(exc, APIStatusError)
                and isinstance(exc.body, dict)
            ):
                code = exc.body.get("code")
                if type(code) is str and code in {
                    "included_capacity_unavailable",
                    "purchase_in_progress",
                }:
                    facts = replace(facts, code=code)
            failure = CloudErrorMapper.from_facts(facts, operation)
        else:
            return
        try:
            raise failure from None
        finally:
            # contextlib throws the original into this generator, so Python
            # can still set its implicit context outside the except block.
            failure.__context__ = None

    @asynccontextmanager
    async def _request(
        self, operation: str, minimum: Billing
    ) -> AsyncIterator[AsyncMobilerun]:
        mode = self._billing.require(minimum, operation)
        async with self._client(mode) as sdk:
            with self._errors(operation):
                yield sdk
