"""A run-local view over the core provider selected by an async device."""

from __future__ import annotations

import asyncio
import re
from typing import cast

from mobilerun_core import AsyncDevice, Observation
from pydantic import JsonValue

from mobilerun.config.settings import get_settings
from mobilerun.models.screen import ModelGeometry, ProjectedElement, ScreenView
from mobilerun.utils.images import fit_dimensions_to_max_side
from mobilerun.utils.prompts import load_prompt_text
from mobilerun.utils.redaction import Redactor, mask_secure_ui
from mobilerun.utils.screen.fingerprint import observation_fingerprint
from mobilerun.utils.screen.labels import element_label

from .filters import filter_elements, legacy_elements
from .formatter import format_screen, format_screenshot_only
from .options import ScreenOptions
from .snapshot import ScreenSnapshot

_NORMALIZED_NOTE = load_prompt_text("state/normalized_state_note.md")
_IOS_SPRINGBOARD = "com.apple.springboard"
_IOS_CLOCK = re.compile(r"\d{1,2}:\d{2}")


class ScreenProvider:
    """Project observations without replacing the device's read-only provider."""

    def __init__(
        self,
        device: AsyncDevice,
        *,
        options: ScreenOptions | None = None,
        redactor: Redactor | None = None,
    ) -> None:
        self._device = device
        self._options = options if options is not None else ScreenOptions()
        self._redactor = redactor if redactor is not None else Redactor()
        self._current: ScreenSnapshot | None = None

    @property
    def current(self) -> ScreenSnapshot | None:
        """Last successfully projected observation, or None before the first read."""
        return self._current

    async def observe(self, *, screenshot: bool | None = None) -> ScreenSnapshot:
        """Read once; default to an image only for a screenshot-only provider."""
        if screenshot is None:
            screenshot = not self._device.state_provider.tree_supported
        observation = await self._device.observe(screenshot=screenshot)
        state = await asyncio.to_thread(self._project, observation)
        self._current = state
        return state

    def _project(self, observation: Observation) -> ScreenSnapshot:
        input_size = observation.geometry.input_size
        if input_size is not None and min(input_size) <= 0:
            input_size = None
        normalized = self._options.normalized and input_size is not None
        image = observation.screenshot
        model_size = None
        if image is not None:
            pixel_size = observation.geometry.screenshot_size
            if pixel_size is None or min(pixel_size) <= 0:
                raise ValueError(
                    "Observation has a screenshot without pixel dimensions"
                )
            policy = self._options.vision_resize_policy
            model_size = (
                policy.effective_dims(*pixel_size)
                if policy is not None
                else fit_dimensions_to_max_side(
                    pixel_size[0],
                    pixel_size[1],
                    get_settings().MOBILERUN_MODEL_SCREENSHOT_MAX_SIDE,
                )
            )
            if min(model_size) <= 0:
                raise ValueError("Vision policy returned invalid screenshot dimensions")

        native_elements = observation.elements or ()
        legacy_ios = observation.source_format == "ios-legacy"
        targets = (
            legacy_elements(native_elements)
            if legacy_ios
            else filter_elements(
                native_elements, input_size, concise=self._options.detail == "concise"
            )
        )
        first_index = 0 if legacy_ios else 1
        indices = {
            node.node_id: index for index, node in enumerate(targets, first_index)
        }
        focus = observation.focused_input
        focused_index = indices.get(focus.node_id) if focus is not None else None
        geometry = ModelGeometry(
            input_size=input_size, model_size=model_size, normalized=normalized
        )
        rows = tuple(
            ProjectedElement.from_element(
                node,
                index=index,
                parent_index=(
                    indices.get(node.parent_id) if node.parent_id is not None else None
                ),
                legacy_ios=legacy_ios,
                label=element_label(node, legacy_ios=legacy_ios),
            )
            for index, node in enumerate(targets, first_index)
        )
        phone = observation.phone_state
        phone_state: dict[str, JsonValue] = {}
        if phone is not None:
            current_app, package_name = phone.current_app, phone.package_name
            if self._device.info().platform == "ios":
                raw_tree = (observation.raw_state or {}).get("raw_a11y_tree")
                if package_name == _IOS_SPRINGBOARD or (
                    isinstance(raw_tree, str) and "Home screen icons" in raw_tree
                ):
                    package_name = _IOS_SPRINGBOARD
                    if not current_app or _IOS_CLOCK.fullmatch(current_app):
                        current_app = "Home Screen"
            phone_state = {
                key: value
                for key, value in (
                    ("currentApp", current_app),
                    ("packageName", package_name),
                    ("activityName", phone.activity_name),
                    ("keyboardVisible", phone.keyboard_visible),
                    ("isEditable", phone.editable),
                )
                if value is not None
            }
        focused = observation.focused_text or ""

        # The raw scan covers secure nodes filtered out of the prompt and native
        # flags (e.g. Android inputType) not yet present on core's Element.
        # Raw data is never copied into the snapshot.
        unmasked: dict[str, JsonValue] = {
            "elements": [row.model_dump(mode="json") for row in rows]
        }
        masked = mask_secure_ui(
            unmasked,
            retain_targeting=True,
            raw_state=cast(JsonValue, observation.raw_state),
        )
        secure = masked is not unmasked or any(
            node.password is True for node in native_elements
        )
        if secure or self._redactor.sensitive_ui:
            image = None
            model_size = None
            geometry = geometry.model_copy(update={"model_size": None})
        if secure:
            phone_state = {}
            focused = "***"
        if self._redactor.sensitive_ui:
            # Opaque values cannot be checked against candidate text. Keep only
            # targeting geometry in memory; ScreenView serialization hides it all.
            rows = tuple(
                ProjectedElement(
                    index=row.index,
                    bounds=row.bounds,
                    clickable=row.clickable,
                    enabled=row.enabled,
                    visible=row.visible,
                    long_clickable=row.long_clickable,
                    parent_index=row.parent_index,
                )
                for row in rows
            )
            phone_state = {}
            focused = "***"
            focused_index = None
        else:
            # Masking a secure row removes its metadata. A missing flag must not
            # turn a known non-target into a target of unknown reachability.
            denied = (
                {
                    row.index: {
                        key: False
                        for key in ("clickable", "enabled", "visible")
                        if getattr(row, key) is False
                    }
                    for row in rows
                }
                if secure
                else {}
            )
            clean_rows = cast(
                list[dict[str, JsonValue]],
                self._redactor.redact_json(masked["elements"]),
            )
            rows = tuple(
                ProjectedElement.model_validate(
                    {
                        key: value
                        for key, value in row.items()
                        if (
                            key != "bounds"
                            or value is None
                            or (
                                isinstance(value, list)
                                and all(type(part) is int for part in value)
                            )
                        )
                        and (key not in _TYPED_SCALARS or value != "***")
                    }
                    | (
                        {"label": "***", "password": True}
                        if row.get("isPassword") is True
                        else {}
                    )
                    | denied.get(cast(int, row["index"]), {})
                )
                for row in clean_rows
                if type(row.get("index")) is int
            )
            clean_geometry = cast(
                dict[str, JsonValue],
                self._redactor.redact_json(geometry.model_dump(mode="json")),
            )
            geometry = ModelGeometry(
                input_size=(
                    input_size
                    if clean_geometry["input_size"]
                    == (list(input_size) if input_size else None)
                    else None
                ),
                model_size=(
                    model_size
                    if clean_geometry["model_size"]
                    == (list(model_size) if model_size else None)
                    else None
                ),
                normalized=clean_geometry["normalized"] is True,
            )
            if not any(row.index == focused_index for row in rows):
                focused_index = None
        phone_state = cast(
            dict[str, JsonValue], self._redactor.redact_json(phone_state)
        )
        ui = ScreenView(
            elements=rows,
            phone_state=phone_state,
            focused_text=self._redactor.redact(focused),
            focused_index=focused_index,
            geometry=geometry,
        )
        redactor = self._redactor
        ui._mask_projection = lambda data: redactor.sensitive_ui or (
            data is not None and redactor.redact_json(data) != data
        )

        if not observation.tree_present:
            formatted = format_screenshot_only(model_size, normalized)
        else:
            formatted = format_screen(ui, legacy_ios=legacy_ios)
            if normalized and image is not None:
                formatted += f"\n\n{_NORMALIZED_NOTE}"
            elif model_size is not None and input_size is not None:
                width, height = model_size
                formatted += (
                    f"\n\nAll coordinates in this device state are in the {width}x{height} "
                    "screenshot shown to you, which carries a labeled coordinate grid."
                )
        return ScreenSnapshot(
            at=observation.timestamp,
            ui=ui.model_copy(
                update={"formatted_text": self._redactor.redact(formatted)}
            ),
            _pixels=image,
            _targets=tuple(targets),
            _first_index=first_index,
            _redactor=self._redactor,
            _fingerprint=(
                None
                if secure or ui.opaque
                else observation_fingerprint(
                    observation, redactor=self._redactor, include_scope=False
                )
            ),
        )


_TYPED_SCALARS = frozenset(
    {
        "clickable",
        "enabled",
        "visible",
        "long_clickable",
        "editable",
        "password",
        "checked",
        "parent_index",
        "legacy_ios",
    }
)
