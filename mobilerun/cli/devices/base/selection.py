"""Own an SDK client for the lifetime of one CLI command."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mobilerun_core.domains.cloud import CloudClient

from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.errors.base import CredentialError
from mobilerun.errors.cloud import CloudAuthRequired


@asynccontextmanager
async def open_client(
    *,
    base_url: str | None = None,
    cloud: bool = False,
    local_only: bool = False,
) -> AsyncIterator[CloudClient | None]:
    """Own one command's SDK client, without requiring login for local work."""
    session = None
    if not local_only:
        try:
            session = cloud_client(base_url=base_url)
        except CloudAuthRequired:
            if cloud:
                raise CloudAuthRequired("No cloud API key found.") from None
        except CredentialError:
            if cloud:
                raise
    if session is None:
        yield None
        return
    async with session as run:
        yield run
