"""Capture native observations without dispatching phone actions."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from mobilerun_core import (
    AsyncDevice,
    FocusEvidence,
    Observation,
    ScreenGeometry,
    Secret,
)

from mobilerun.models import Fingerprint
from mobilerun.utils.screen.fingerprint import observation_fingerprint
from mobilerun.utils.screen.masking import mask_observation
from mobilerun.utils.screen.observation import observation_ui

Phase = Literal["before", "after"]
ScreenFiles = dict[Literal["json", "png"], str]


@dataclass(frozen=True)
class ScreenSample:
    """Screen evidence; when masking, pixels require a usable accessibility tree."""

    observation: Observation | None = field(repr=False)
    state_captured: bool
    fingerprint: Fingerprint | None

    @classmethod
    async def capture(
        cls,
        device: AsyncDevice,
        secrets: tuple[Secret, ...] = (),
        *,
        mask: bool = False,
    ) -> ScreenSample:
        observation = None
        if device.supports("observe_tree"):
            try:
                observation = await device.observe(screenshot=True)
            except Exception:
                with suppress(Exception):
                    observation = await device.observe(screenshot=False)
        if not mask and observation is None:
            with suppress(Exception):
                screenshot = await device.screenshot_bytes()
                observation = Observation(
                    timestamp=datetime.now(UTC),
                    source_format=device.observation_format,
                    focused_app=None,
                    focused_input=None,
                    focus_evidence=FocusEvidence.UNKNOWN,
                    elements=None,
                    geometry=ScreenGeometry(screenshot_size=None, input_size=None),
                    screenshot=screenshot,
                    device_id=device.observation_device_id,
                    observation_id=uuid4().hex,
                )
        fingerprint = None
        if observation is not None:
            fingerprint = await asyncio.to_thread(
                observation_fingerprint, observation, secrets=secrets
            )
            if mask:
                observation = await asyncio.to_thread(
                    mask_observation, observation, secrets
                )
        return cls(
            observation,
            observation is not None and observation.tree_present,
            fingerprint,
        )

    def save(self, run_dir: Path, index: int, phase: Phase) -> ScreenFiles:
        """Write captured files before publishing their row links."""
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
