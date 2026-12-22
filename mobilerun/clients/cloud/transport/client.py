"""Shared SDK client factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mobilerun_core import AsyncMobilerun as CoreMobilerun
from mobilerun_sdk import AsyncMobilerun
from pydantic import SecretStr


def core_session(
    *,
    api_key: str | SecretStr | None = None,
    base_url: str | None = None,
    client: AsyncMobilerun | None = None,
) -> CoreMobilerun:
    """Construct a core session, optionally borrowing a shared SDK client."""
    if client is not None:
        if api_key is not None or base_url is not None:
            raise ValueError("client cannot be combined with api_key or base_url")
        return CoreMobilerun(client=client)
    return CoreMobilerun(
        bearer=(
            api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        ),
        base_url=base_url,
    )


def cloud_client(
    api_key: str | SecretStr | None = None,
    base_url: str | None = None,
) -> AsyncMobilerun:
    """Construct a client; callers own its lifetime."""
    return core_session(api_key=api_key, base_url=base_url).client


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
        yield client
