"""Record screen evidence alongside native actions."""

import asyncio

from mobilerun_core import ActionCall, ActionEvent, AsyncDevice

from mobilerun.config.settings import get_settings
from mobilerun.models import Fingerprint

from .evidence import ScreenSample
from .recording import ActionRecording


class ScreenRecording(ActionRecording):
    """Add fresh UI and original PNG evidence before and after each action."""

    _before: ScreenSample | None = None

    async def checkpoint(self) -> Fingerprint | None:
        """Read a structural guard without creating a row or writing files."""
        sample = await self._sample() if self._allowed() else None
        return sample.fingerprint(self.redactor) if sample is not None else None

    async def before_action(self, device: AsyncDevice, call: ActionCall) -> None:
        """Read pre-action evidence from the same device outside its transport lock."""
        await super().before_action(device, call)
        self._before = None
        if self._allowed() and not self._in_extension():
            self._before = await self._sample()

    async def after_action(self, device: AsyncDevice, event: ActionEvent) -> None:
        """Read and save post-action evidence unless dispatch was cancelled."""
        try:
            await super().after_action(device, event)
        finally:
            self._before = None

    def _before_sample(self) -> ScreenSample | None:
        return self._before

    async def _sample(self, *, after: bool = False) -> ScreenSample:
        # Settling is recorder-only: a host timer avoids recording another action.
        if after and (settle := get_settings().MOBILERUN_RUN_SETTLE_SECONDS):
            await asyncio.sleep(settle)
        return await ScreenSample.capture(self.device)
