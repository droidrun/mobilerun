"""Connection ownership and the SDK error boundary for account resources."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mobilerun_sdk import AsyncMobilerun


class CloudResource:
    """Bind authorization and connection settings once; never close a borrowed SDK."""

    def __init__(
        self,
        *,
        client: AsyncMobilerun | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._sdk = client
        self._api_key = api_key
        self._base_url = base_url

    @asynccontextmanager
    async def _request(self, key: str) -> AsyncIterator[AsyncMobilerun]:
        from mobilerun.clients.cloud.transport.client import use_cloud_client

        async with use_cloud_client(self._sdk, self._api_key, self._base_url) as sdk:
            yield sdk
