"""Explicit permission to apply a Connect proxy on the preflight device."""

from collections.abc import Coroutine
from functools import partial
from typing import Any

from mobilerun_core import ConnectProxyRef, Device
from mobilerun_core.domains import Proxy, interface_of


async def apply(proxy: Proxy | ConnectProxyRef, device: Device) -> None:
    """Apply the selected Connect proxy without replacing existing routing."""
    await device.set_proxy(ConnectProxyRef(proxy.id))


def apply_proxy(proxy: Proxy) -> partial[Coroutine[Any, Any, None]]:
    """Select only proxy application for a local operator's preflight device."""
    if isinstance(proxy, type) or interface_of(proxy).cls is not Proxy:
        raise TypeError("Expected a Core account proxy")
    return partial(apply, proxy)
