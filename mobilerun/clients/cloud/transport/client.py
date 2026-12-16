"""Shared SDK client factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mobilerun_core import AsyncMobilerun as CoreMobilerun
from mobilerun_sdk import AsyncMobilerun
from pydantic import SecretStr

from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings
from mobilerun.errors.cloud import CloudAuthRequired
from mobilerun.utils.network.quiet import quiet_transport_logs


class _GuardedCloudClient(AsyncMobilerun):
    """Keep SDK and transport diagnostics private for each request."""

    async def request(self, *args: Any, **kwargs: Any) -> Any:
        with quiet_transport_logs("mobilerun_sdk._base_client"):
            return await super().request(*args, **kwargs)


def _resolve_api_key(api_key: str | SecretStr | None) -> str:
    key = (
        api_key if api_key is not None else LoginStore.from_settings().resolve_api_key()
    )
    if not key:
        raise CloudAuthRequired(code="credentials_required")
    return key.get_secret_value() if isinstance(key, SecretStr) else key


@asynccontextmanager
async def core_session(
    *,
    api_key: str | SecretStr | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> AsyncIterator[CoreMobilerun]:
    """Own the guarded SDK client and the core session that borrows it."""
    async with cloud_client(api_key, base_url) as client:
        async with CoreMobilerun(client=client, **kwargs) as session:
            yield session


def cloud_client(
    api_key: str | SecretStr | None = None,
    base_url: str | None = None,
) -> AsyncMobilerun:
    """Construct a client; callers own its lifetime."""
    return _GuardedCloudClient(
        api_key=_resolve_api_key(api_key),
        base_url=base_url or get_settings().MOBILERUN_CLOUD_BASE_URL,
    )


@asynccontextmanager
async def use_cloud_client(
    client: AsyncMobilerun | None,
    api_key: str | None,
    base_url: str | None,
) -> AsyncIterator[AsyncMobilerun]:
    """Borrow an existing SDK or open one that closes when the context exits."""
    if client is None:
        async with cloud_client(api_key, base_url) as owned:
            yield owned
    else:
        # Borrowed SDKs may not have been created by our factory.
        with quiet_transport_logs("mobilerun_sdk._base_client"):
            yield client
