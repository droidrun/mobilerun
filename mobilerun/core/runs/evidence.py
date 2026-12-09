"""Capture native observations without dispatching phone actions."""

from __future__ import annotations

import json
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import uuid4

from mobilerun_core import AsyncDevice, FocusEvidence, Observation, ScreenGeometry
from PIL import Image

from mobilerun.models import Fingerprint
from mobilerun.utils.screen.fingerprint import observation_fingerprint
from mobilerun.utils.screen.observation import observation_ui

Phase = Literal["before", "after"]
ScreenFiles = dict[Literal["json", "png"], str]


@dataclass(frozen=True)
class ScreenSample:
    """Two independent reads; unsupported UI does not suppress a screenshot."""

    observation: Observation | None = field(repr=False)
    state_captured: bool

    @classmethod
    async def capture(cls, device: AsyncDevice) -> ScreenSample:
        at = datetime.now(UTC)
        observation = None
        with suppress(Exception):
            if device.supports("observe_tree"):
                observation = await device.observe(screenshot=False)
        state_captured = observation is not None
        screenshot = None
        with suppress(Exception):
            screenshot = await device.screenshot_bytes()
        if screenshot is not None:
            size = None
            with suppress(
                OSError, SyntaxError, ValueError, Image.DecompressionBombError
            ):
                with Image.open(BytesIO(screenshot)) as image:
                    size = image.size
            if observation is None:
                observation = Observation(
                    timestamp=at,
                    source_format=device.observation_format,
                    focused_app=None,
                    focused_input=None,
                    focus_evidence=FocusEvidence.UNKNOWN,
                    elements=None,
                    geometry=ScreenGeometry(screenshot_size=size, input_size=None),
                    screenshot=screenshot,
                    device_id=device.observation_device_id,
                    observation_id=uuid4().hex,
                )
            else:
                observation = replace(
                    observation,
                    screenshot=screenshot,
                    geometry=replace(observation.geometry, screenshot_size=size),
                )
        return cls(observation, state_captured)

    def fingerprint(self) -> Fingerprint | None:
        if self.observation is None:
            return None
        return observation_fingerprint(self.observation)

    def save(self, run_dir: Path, index: int, phase: Phase) -> ScreenFiles:
        """Write files before publishing their row links; keep PNG bytes unchanged."""
        files: ScreenFiles = {}
        observation = self.observation
        if observation is None:
            return files
        stem = f"screens/{index}.{phase}"
        (run_dir / "screens").mkdir(mode=0o700, exist_ok=True)
        if self.state_captured:
            ui = observation_ui(observation)
            files["json"] = f"{stem}.json"
            (run_dir / files["json"]).write_text(
                json.dumps(
                    {"at": observation.timestamp.isoformat(), "ui": ui}, allow_nan=False
                ),
                encoding="utf-8",
            )
        if observation.screenshot is not None:
            files["png"] = f"{stem}.png"
            (run_dir / files["png"]).write_bytes(observation.screenshot)
        return files
