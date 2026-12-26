"""Names, context and resource ownership for standalone extensions."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, ClassVar

from mobilerun_core import ConnectProxyRef, Device
from mobilerun_core.domains import Resource

from mobilerun.errors.operators import ExtensionBindError, ExtensionClosed
from mobilerun.models.cloud_task import CloudTaskInputs
from mobilerun.models.context import ContextItem

if TYPE_CHECKING:
    from mobilerun.core.runs import ActionRecording


class Extension:
    """A standalone resource that can contribute tools and context to operators.

    ``is_cloud``: eligible for hosted Mobilerun scripts. ``cloud_native``:
    can be passed to CloudAgentOperator.
    """

    default_name: ClassVar[str] = "extension"
    is_cloud: bool = False
    cloud_native: bool = False
    _short_tool_names: bool = False
    _grant_ids: tuple[tuple[str, tuple[str | None, ...]], ...] = ()
    _connect_proxy_ids: frozenset[str] = frozenset()
    _resource_device: Callable[[], Device] | None = None
    # Frozen selection for replay, independent of mutable public context data.
    # Each entry holds the resolved ID, package, name and available fields.
    _credential_refs: tuple[tuple[str, str | None, str, tuple[str, ...]], ...] = ()
    requires: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, *, name: str | None = None) -> None:
        self._name = self.default_name if name is None else name
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", self._name):
            raise ValueError("Extension names must match [a-z][a-z0-9_]{0,31}")
        self._lifecycle_lock = asyncio.Lock()
        self._closed = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def recorder(self) -> ActionRecording | None:
        """The innermost active recorder covering this extension in the current task."""
        from mobilerun.core.runs import ActionRecording

        return ActionRecording._for_extension(self)

    def check_bind(self, device: Device, *, native: bool = True) -> None:
        """Validate pairing; ``native=False`` skips only native device checks."""
        if self._closed:
            raise ExtensionClosed(f"Extension {self.name!r} is closed")
        if not native:
            return
        if self._connect_proxy_ids and ConnectProxyRef not in device.proxy_types:
            raise ExtensionBindError(
                "The supplied device does not accept ConnectProxyRef proxies"
            )
        required = (
            self.requires | {"type_secret"} if self._credential_refs else self.requires
        )
        if self._connect_proxy_ids:
            required = required | {"set_proxy"}
        missing = sorted(verb for verb in required if not device.supports(verb))
        if missing:
            raise ExtensionBindError(
                f"Extension {self.name!r} requires device actions: {', '.join(missing)}"
            )

    async def context(self) -> Sequence[ContextItem]:
        """Return public metadata for an operator."""
        return ()

    async def cloud_task_resources(self) -> Sequence[Resource]:
        """Contribute core resources to a cloud task; send only kind and owner ID."""
        return ()

    async def cloud_task_inputs(self) -> CloudTaskInputs:
        """Return cloud task credential references by package and name."""
        return CloudTaskInputs()

    async def close(self) -> None:
        """Run cleanup once after a successful close."""
        async with self._lifecycle_lock:
            if not self._closed:
                await self.on_close()
                self._closed = True

    async def on_close(self) -> None:
        """Release only resources owned by this extension."""
