"""Scope consent for model-selected indexed taps to one device handle."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from mobilerun_core import Device


class IndexedTapApproval:
    """Deny core requests except indexed taps on the armed handle."""

    def __init__(self) -> None:
        self._scope: str | None = None
        self._active: object | None = None
        self._grant: ContextVar[object | None] = ContextVar(
            "indexed_tap_grant", default=None
        )

    async def __call__(self, action: str, args: dict[str, Any]) -> bool:
        return (
            self._scope is not None
            and self._grant.get() is self._active
            and action == "device.tap_element"
            and args.get("observation_device_id") == self._scope
        )

    @contextmanager
    def arm(self, device: Device) -> Iterator[None]:
        """Grant access for one run; reject another grant until it exits."""
        if self._scope is not None:
            raise RuntimeError("Indexed tap approval is already armed")
        if not device.supports("tap_element"):
            yield
            return
        self._scope = device.observation_device_id
        self._active = object()
        token = self._grant.set(self._active)
        try:
            yield
        finally:
            self._scope = None
            self._active = None
            self._grant.reset(token)
