"""Connection ownership and the SDK error boundary for account resources."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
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
        billing: Billing | str | None = None,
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
        from mobilerun_sdk import APIError

        from mobilerun.clients.cloud.errors import CloudErrorMapper

        try:
            yield
        except (APIError, httpx.HTTPError, httpx.InvalidURL) as exc:
            failure = CloudErrorMapper.from_exception(exc, operation)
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
        self, operation: str, minimum: Billing, *, billing: Billing | str | None = None
    ) -> AsyncIterator[AsyncMobilerun]:
        mode = self._billing_policy(billing).require(minimum, operation)
        async with self._client(mode) as sdk:
            with self._errors(operation):
                yield sdk

    def _billing_policy(self, billing: Billing | str | None) -> BillingPolicy:
        return self._billing if billing is None else BillingPolicy(billing)
