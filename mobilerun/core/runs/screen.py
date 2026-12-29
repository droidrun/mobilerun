"""Record screen evidence alongside native actions."""

import asyncio
from collections.abc import Sequence
from pathlib import Path

from mobilerun_core import ActionCall, ActionEvent, Device

from mobilerun.config.settings import get_settings
from mobilerun.core.extensions import Extension
from mobilerun.models import Actor, RunKind
from mobilerun.utils.screen.masking import masking_resources, selected_secrets

from .evidence import ScreenSample
from .recording import ActionRecording


class ScreenRecording(ActionRecording):
    """Capture before/after evidence on the caller's device.

    Set mask=True to replace password and credential values in UI tree text,
    descriptions and hints with "***" and black out their screenshot areas.
    By default screens are raw and may store secrets in recordings.
    """

    _before: ScreenSample | None = None

    def __init__(
        self,
        device: Device,
        *,
        runs_dir: Path | None = None,
        kind: RunKind = "recording",
        source_macro: str | None = None,
        by: Actor = "script",
        extensions: Sequence[Extension] | None = None,
        resources: Sequence[object] = (),
        mask: bool = False,
    ) -> None:
        self._resources = masking_resources(resources, mask=mask)
        if mask:
            for extension in extensions or ():
                if not isinstance(extension, Extension):
                    raise ValueError(
                        "Only extensions belong in extensions=. Pass credentials in resources=."
                    )
                if extension._credential_refs and not self._resources:
                    raise ValueError(
                        "Pass selected credentials in resources= for masked recording."
                    )
        super().__init__(
            device,
            runs_dir=runs_dir,
            kind=kind,
            source_macro=source_macro,
            by=by,
            extensions=extensions,
        )
        self._mask = mask

    @property
    def resources(self) -> tuple[object, ...]:
        """Borrowed inputs for masking and replay fingerprints."""
        return self._resources

    @property
    def mask(self) -> bool:
        """Whether this recorder masks UI tree fields and screenshot regions."""
        return self._mask

    async def before_action(self, device: Device, call: ActionCall) -> None:
        """Read pre-action evidence from the same device outside its transport lock."""
        await super().before_action(device, call)
        self._before = None
        if self._allowed() and not self._in_tool():
            self._before = await self._sample()

    async def after_action(self, device: Device, event: ActionEvent) -> None:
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
        return await ScreenSample.capture(
            self.device,
            selected_secrets(self.resources),
            mask=self._mask,
        )
