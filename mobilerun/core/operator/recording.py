"""Borrow or own evidence for a single operator run."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Protocol

from mobilerun_core import Device

from mobilerun.core.extensions import Extension
from mobilerun.core.runs import (
    ActionRecording,
    ScreenRecording,
    recording_policy,
    recording_scope,
)
from mobilerun.utils.screen.masking import masking_resources, selected_secrets


def check_recorder(
    device: Device, recorder: ActionRecording | None, resources: Sequence[object]
) -> None:
    if recorder is not None and recorder.device is not device:
        raise ValueError("A borrowed recorder must use the same device")
    if recorder is not None and (recorder._hooks is None or recorder._finished):
        raise ValueError("A borrowed recorder must be active")
    if isinstance(recorder, ScreenRecording):
        for resource in masking_resources(resources, mask=recorder.mask):
            if selected_secrets((resource,)) and not any(
                resource is covered for covered in recorder.resources
            ):
                raise ValueError(
                    "Borrowed recorder does not cover credential resources"
                )


class _Recording(Protocol):
    @property
    def enabled(self) -> bool: ...


class _Config(Protocol):
    @property
    def recording(self) -> _Recording: ...


@asynccontextmanager
async def recording_session(
    device: Device,
    record: bool | None,
    config: _Config,
    *,
    recorder: ActionRecording | None = None,
    full_evidence: bool = False,
    mask_recordings: bool = False,
    extensions: Sequence[Extension] = (),
    resources: Sequence[object] = (),
) -> AsyncIterator[tuple[ActionRecording | None, bool]]:
    """Yield the active recorder and whether we own the recorder."""
    check_recorder(device, recorder, resources)
    enabled = recording_policy()[0] and (
        config.recording.enabled if record is None else record
    )
    with recording_scope(enabled=enabled, by="agent"):
        if not enabled or recorder is not None:
            yield recorder if enabled else None, False
            return
        recording = (
            ScreenRecording(
                device,
                kind="agent",
                by="agent",
                extensions=extensions,
                resources=resources,
                mask=mask_recordings,
            )
            if full_evidence
            else ActionRecording(
                device, kind="agent", by="agent", extensions=extensions
            )
        )
        async with recording as owned:
            yield owned, True
