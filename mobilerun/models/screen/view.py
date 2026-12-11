"""Typed model-facing screen data, independent of native action targets."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
)

from .element import ProjectedElement
from .geometry import ModelGeometry


class ScreenView(BaseModel):
    """Sanitized prompt evidence, without screenshots or native handles."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    formatted_text: str = Field(default="", repr=False)
    focused_text: str = Field(default="", repr=False)
    phone_state: dict[str, JsonValue] = Field(default_factory=dict, repr=False)
    elements: tuple[ProjectedElement, ...] = Field(default=(), repr=False)
    focused_index: int | None = Field(default=None, repr=False)
    geometry: ModelGeometry = Field(default_factory=ModelGeometry, repr=False)

    def element(self, index: int) -> ProjectedElement | None:
        """Find a prompt row by its displayed index."""
        return next((row for row in self.elements if row.index == index), None)
