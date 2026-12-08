"""Shared SDK client factory."""

from contextlib import AbstractAsyncContextManager, nullcontext

from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.billing.policy import require
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings
from mobilerun.errors.cloud import CloudAuthRequired
from mobilerun.models.billing import Billing


def cloud_client(
    api_key: str | None = None,
    base_url: str | None = None,
    *,
    billing: Billing | str,
) -> AsyncMobilerun:
    """Construct a client; callers own its lifetime."""
    require("cloud_client", billing)
    key = (
        api_key if api_key is not None else LoginStore.from_settings().resolve_api_key()
    )
    if not key:
        raise CloudAuthRequired(code="credentials_required")
    return AsyncMobilerun(
        api_key=key,
        base_url=base_url or get_settings().MOBILERUN_CLOUD_BASE_URL,
    )


def use_cloud_client(
    client: AsyncMobilerun | None,
    api_key: str | None,
    base_url: str | None,
    *,
    billing: Billing,
) -> AbstractAsyncContextManager[AsyncMobilerun]:
    """Borrow an existing SDK or open one that closes when the context exits."""
    if client is not None:
        return nullcontext(client)
    return cloud_client(api_key, base_url, billing=billing)
