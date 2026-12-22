"""Own a core client for the lifetime of one CLI command."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mobilerun_core import AsyncMobilerun
from mobilerun_core.errors import CloudCredentialsRequired

from mobilerun.clients.cloud.transport.client import core_session
from mobilerun.config.settings import get_settings
from mobilerun.errors.base import CredentialError


@asynccontextmanager
async def open_client(
    *,
    base_url: str | None = None,
    cloud: bool = False,
    local_only: bool = False,
) -> AsyncIterator[AsyncMobilerun]:
    """Own one command's core client, without requiring login for local work."""
    session = None
    if not local_only:
        try:
            session = core_session(base_url=base_url)
        except CloudCredentialsRequired:
            if cloud:
                raise
        except CredentialError:
            if cloud:
                raise
    if session is None:
        session = AsyncMobilerun(
            base_url=base_url or get_settings().MOBILERUN_CLOUD_BASE_URL,
        )
    async with session as run:
        yield run
