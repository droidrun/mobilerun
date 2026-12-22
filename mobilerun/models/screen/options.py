"""Screen presentation options; native provider selection stays with the device."""

from dataclasses import dataclass
from typing import Literal, Protocol


class VisionResizePolicy(Protocol):
    """The active vision model's effective input dimensions."""

    def effective_dims(self, width: int, height: int) -> tuple[int, int]: ...


@dataclass(frozen=True)
class ScreenOptions:
    """Prompt detail, coordinate protocol, and optional model resize policy."""

    detail: Literal["concise", "detailed"] = "detailed"
    normalized: bool = False
    vision_resize_policy: VisionResizePolicy | None = None
