"""A model-facing element without any native identities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ConfigDict, Field

from .geometry import Bounds

if TYPE_CHECKING:
    from mobilerun_core import Element


class ProjectedElement(BaseModel):
    """A prompt row, never a native dispatch target. Bounds are in input units."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    index: int
    label: str = Field(default="", repr=False)
    class_name: str = Field(default="", repr=False)
    resource_id: str = Field(default="", repr=False)
    description: str = Field(default="", repr=False)
    hint: str = Field(default="", repr=False)
    value: str = Field(default="", repr=False)
    bounds: Bounds | None = Field(default=None, repr=False)
    clickable: bool | None = None
    enabled: bool | None = None
    visible: bool | None = None
    long_clickable: bool | None = None
    editable: bool | None = None
    password: bool | None = None
    checked: bool | None = None
    parent_index: int | None = None
    legacy_ios: bool = False

    @classmethod
    def from_element(
        cls,
        node: Element,
        *,
        index: int,
        parent_index: int | None,
        legacy_ios: bool,
        label: str,
    ) -> Self:
        """Project a native element into a prompt row without its native identity."""
        bounds = None
        if node.bounds is not None:
            left, top, right, bottom = node.bounds
            bounds = (int(left), int(top), int(right), int(bottom))
        return cls(
            index=index,
            parent_index=parent_index,
            legacy_ios=legacy_ios,
            bounds=bounds,
            label=label,
            class_name=node.class_name or "",
            resource_id=node.resource_id or "",
            description=node.content_description or "",
            hint=node.hint or node.placeholder or "",
            value=node.value or "",
            clickable=node.clickable,
            enabled=node.enabled,
            visible=node.visible,
            long_clickable=node.long_clickable,
            editable=node.editable,
            password=node.password,
            checked=bool(node.checked) if node.checkable else None,
        )
