"""Connection ownership and the SDK error boundary for account resources."""

from __future__ import annotations

import warnings
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mobilerun_core.domains.cloud import CloudClient


class CloudResource:
    """Bind authorization and connection settings once; never close a borrowed SDK."""

    def __init__(
        self,
        *,
        client: CloudClient | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        overrides = api_key is not None or base_url is not None
        if client is not None and overrides:
            warnings.warn(
                "Passing api_key or base_url with client is deprecated. "
                "The supplied client takes precedence and both overrides are ignored.",
                DeprecationWarning,
                stacklevel=2,
            )
            api_key = base_url = None
        self._sdk = client
        self._api_key = api_key
        self._base_url = base_url

    def listed_connection(self, connection: dict[str, Any]) -> dict[str, Any]:
        """Forward only effective options to handles built from a listing."""
        if self._sdk is not None:
            return {"client": self._sdk}
        return connection

    @staticmethod
    @contextmanager
    def _errors(
        key: str | None = None, *, label: str = "Cloud request"
    ) -> Iterator[None]:
        import httpx
        from mobilerun_core.domains.cloud import APIError

        from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper

        try:
            yield
        except (APIError, httpx.HTTPError, httpx.InvalidURL) as exc:
            failure = CloudErrorMapper.from_exception(exc, key, label=label)
        else:
            return
        try:
            raise failure from None
        finally:
            # contextlib throws the original into this generator, so Python
            # can still set its implicit context outside the except block.
            failure.__context__ = None

    @asynccontextmanager
    async def _request(self, key: str) -> AsyncIterator[CloudClient]:
        from mobilerun.clients.cloud.transport.client import use_cloud_client

        async with use_cloud_client(self._sdk, self._api_key, self._base_url) as sdk:
            with self._errors(key):
                yield sdk
