"""Names, context and resource ownership for standalone extensions."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

from mobilerun_core import AsyncDevice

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
    is_cloud: ClassVar[bool] = False
    cloud_native: ClassVar[bool] = False
    requires: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, *, name: str | None = None) -> None:
        self._name = self.default_name if name is None else name
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", self._name):
            raise ValueError("Extension names must match [a-z][a-z0-9_]{0,31}")
        self._lifecycle_lock = asyncio.Lock()
        self._closed = False
        self.recorder: ActionRecording | None = None

    @property
    def name(self) -> str:
        return self._name

    def check_bind(self, device: AsyncDevice, *, native: bool = True) -> None:
        """Validate pairing; ``native=False`` skips only native device checks."""
        if self._closed:
            raise ExtensionClosed(f"Extension {self.name!r} is closed")
        if not native:
            return
        missing = sorted(verb for verb in self.requires if not device.supports(verb))
        if missing:
            raise ExtensionBindError(
                f"Extension {self.name!r} requires device actions: {', '.join(missing)}"
            )

    async def context(self) -> Sequence[ContextItem]:
        """Return public metadata for an operator."""
        return ()

    async def cloud_task_inputs(self) -> CloudTaskInputs:
        """Contribute server-side task references, never secret values."""
        return CloudTaskInputs()

    async def close(self) -> None:
        """Run cleanup once after a successful close."""
        async with self._lifecycle_lock:
            if not self._closed:
                await self.on_close()
                self._closed = True

    async def on_close(self) -> None:
        """Release only resources owned by this extension."""
