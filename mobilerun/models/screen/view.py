"""Typed model-facing screen data, independent of native action targets."""

from collections.abc import Callable
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from pydantic_core import to_jsonable_python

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
    _mask_projection: Callable[[JsonValue], bool] | None = PrivateAttr(default=None)

    def element(self, index: int) -> ProjectedElement | None:
        """Find a prompt row by its displayed index."""
        return next((row for row in self.elements if row.index == index), None)

    @property
    def opaque(self) -> bool:
        """An opaque credential may be present even without a known literal."""
        return self._mask_projection is not None and self._mask_projection(None)

    @model_serializer(mode="wrap")
    def _serialize(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        if not self.opaque:
            data = handler(self)
            if self._mask_projection is None:
                return data
            if not self._mask_projection(to_jsonable_python(data)):
                return data
        return ScreenView(formatted_text="***", focused_text="***").model_dump(
            mode=info.mode
        )
