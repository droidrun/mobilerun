"""Owned HTTPX clients for signed transfers, separate from the account SDK."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx

from mobilerun.utils.network.quiet import quiet_transport_logs


class SignedHTTP:
    """Keep signed URLs out of transport logs for the lifetime of a transfer."""

    @staticmethod
    @asynccontextmanager
    async def open(client: httpx.AsyncClient) -> AsyncIterator[httpx.AsyncClient]:
        """Open and close the owned transfer client in a quiet task scope."""
        with quiet_transport_logs():
            async with client as opened:
                yield opened
