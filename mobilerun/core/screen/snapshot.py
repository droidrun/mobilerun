"""Live screen evidence pinned to one native observation."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import cast

from mobilerun_core import Element
from pydantic import JsonValue

from mobilerun.models.recording import Fingerprint
from mobilerun.models.screen import ScreenView
from mobilerun.utils.images import resize_image_to_dimensions_with_grid


@dataclass(frozen=True, repr=False)
class ScreenSnapshot:
    """A model projection, with live-only pixels and pinned native targets."""

    at: datetime
    ui: ScreenView
    _pixels: bytes | None = field(repr=False)
    _targets: tuple[Element, ...] = field(repr=False)
    _first_index: int = field(repr=False)
    _fingerprint: Fingerprint | None = field(repr=False)
    has_password_fields: bool = False

    @property
    def screenshot(self) -> bytes | None:
        """Return the default model image, not the native screenshot."""
        return self.render_screenshot()

    def render_screenshot(
        self, *, size: tuple[int, int] | None = None, normalized: bool | None = None
    ) -> bytes | None:
        """Resize original pixels and draw the grid only in the final coordinate space."""
        size = size or self.ui.geometry.model_size
        if self._pixels is None or size is None:
            return None
        if normalized is None:
            normalized = self.ui.geometry.normalized
        return resize_image_to_dimensions_with_grid(
            self._pixels,
            *size,
            divisions=0 if normalized or self.ui.geometry.input_size is None else 10,
        )

    def element(self, index: int) -> Element:
        """Return the exact core target behind a prompt index; never log its values."""
        offset = index - self._first_index
        if not 0 <= offset < len(self._targets):
            raise ValueError(f"No element at screen index {index}")
        return self._targets[offset]

    @property
    def fingerprint(self) -> Fingerprint | None:
        """Return the native observation fingerprint."""
        return self._fingerprint

    def to_json_data(self) -> dict[str, JsonValue]:
        """Export model data, never native targets or screenshot bytes."""
        ui = self.ui.model_dump(mode="json")
        return {"at": self.at.astimezone(UTC).isoformat(), "ui": cast(JsonValue, ui)}
