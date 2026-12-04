"""Read a device proxy's status."""

from typing import Protocol

from mobilerun_core import ProxyStatus


class Proxy(Protocol):
    """Read-only proxy status without configuration or purchase operations."""

    async def status(self) -> ProxyStatus: ...
