"""Own a core client for the lifetime of one CLI command."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from mobilerun_core import AsyncMobilerun

from mobilerun.cli.devices.utils.approval import AsyncHitlGate, cli_hitl_gate
from mobilerun.clients.cloud.transport.client import core_session
from mobilerun.config.settings import get_settings
from mobilerun.errors.base import CredentialError
from mobilerun.errors.cloud import CloudAuthRequired


@asynccontextmanager
async def open_client(
    *,
    base_url: str | None = None,
    cloud: bool = False,
    local_only: bool = False,
    hitl_gate: AsyncHitlGate | None = None,
) -> AsyncIterator[AsyncMobilerun]:
    """Own one command's core client, without requiring login for local work."""
    gate = cli_hitl_gate() if hitl_gate is None else hitl_gate
    async with AsyncExitStack() as stack:
        run = None
        if not local_only:
            try:
                run = await stack.enter_async_context(
                    core_session(base_url=base_url, hitl_gate=gate)
                )
            except CloudAuthRequired:
                if cloud:
                    raise CloudAuthRequired("No cloud API key found.") from None
            except CredentialError:
                if cloud:
                    raise
        if run is None:
            run = await stack.enter_async_context(
                AsyncMobilerun(
                    base_url=base_url or get_settings().MOBILERUN_CLOUD_BASE_URL,
                    hitl_gate=gate,
                )
            )
        yield run
