"""Shared SDK client factory."""

from contextlib import AbstractAsyncContextManager, nullcontext
from typing import Any

from mobilerun_core import AsyncMobilerun as CoreMobilerun
from mobilerun_sdk import AsyncMobilerun
from pydantic import SecretStr

from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings
from mobilerun.errors.cloud import CloudAuthRequired


def _resolve_api_key(api_key: str | SecretStr | None) -> str:
    key = (
        api_key if api_key is not None else LoginStore.from_settings().resolve_api_key()
    )
    if not key:
        raise CloudAuthRequired(code="credentials_required")
    return key.get_secret_value() if isinstance(key, SecretStr) else key


def core_session(
    *,
    api_key: str | SecretStr | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> CoreMobilerun:
    """Construct an authenticated core session; callers own its lifetime."""
    return CoreMobilerun(
        bearer=_resolve_api_key(api_key),
        base_url=base_url or get_settings().MOBILERUN_CLOUD_BASE_URL,
        **kwargs,
    )


def cloud_client(
    api_key: str | SecretStr | None = None,
    base_url: str | None = None,
) -> AsyncMobilerun:
    """Construct a client; callers own its lifetime."""
    return AsyncMobilerun(
        api_key=_resolve_api_key(api_key),
        base_url=base_url or get_settings().MOBILERUN_CLOUD_BASE_URL,
    )


def use_cloud_client(
    client: AsyncMobilerun | None,
    api_key: str | None,
    base_url: str | None,
) -> AbstractAsyncContextManager[AsyncMobilerun]:
    """Borrow an existing SDK or open one that closes when the context exits."""
    if client is not None:
        return nullcontext(client)
    return cloud_client(api_key, base_url)
