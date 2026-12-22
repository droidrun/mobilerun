"""A run-local view over the core provider selected by an async device."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from mobilerun_core import AsyncDevice, Observation, Resource, Secret
from pydantic import JsonValue

from mobilerun.config.settings import IOS_CLOCK, IOS_SPRINGBOARD, get_settings
from mobilerun.models.screen import ModelGeometry, ProjectedElement, ScreenView
from mobilerun.models.screen.options import ScreenOptions
from mobilerun.models.screen.snapshot import ScreenSnapshot
from mobilerun.storage.prompts import load_prompt_text
from mobilerun.utils.images import (
    fit_dimensions_to_max_side,
    resize_image_to_dimensions_with_grid,
)
from mobilerun.utils.screen.fingerprint import observation_fingerprint
from mobilerun.utils.screen.labels import element_label
from mobilerun.utils.screen.masking import is_password_field

from .filters import filter_elements, legacy_elements
from .formatter import format_screen, format_screenshot_only
from .masker import ScreenMasker

_NORMALIZED_NOTE = load_prompt_text("state/normalized_state_note.md")


class ScreenProvider:
    """Project observations without replacing the device's read-only provider.

    Set mask=True to replace password and credential values in UI tree text,
    descriptions and hints with "***" and black out their screenshot areas.
    By default screens are raw and may send secrets to the LLM.
    """

    def __init__(
        self,
        device: AsyncDevice,
        *,
        options: ScreenOptions | None = None,
        resources: Sequence[Resource] = (),
        mask: bool = False,
    ) -> None:
        self._device = device
        self._mask = mask
        self._masker = ScreenMasker(resources)
        self._options = options if options is not None else ScreenOptions()
        self._current: ScreenSnapshot | None = None

    @property
    def current(self) -> ScreenSnapshot | None:
        """Last successfully projected observation, or None before the first read."""
        return self._current

    async def observe(self, *, screenshot: bool | None = None) -> ScreenSnapshot:
        """Read once; default to an image only for a screenshot-only provider."""
        if screenshot is None:
            screenshot = not self._device.state_provider.tree_supported
        native_observation = await self._device.observe(screenshot=screenshot)
        secrets = await self._masker.resolve(warn=self._mask)
        observation = native_observation
        if self._mask:
            observation = await self._masker.mask(native_observation, secrets)
        state = await asyncio.to_thread(
            self._project, observation, native_observation, secrets
        )
        self._current = state
        return state

    def _project(
        self,
        observation: Observation,
        native_observation: Observation,
        secrets: tuple[Secret, ...],
    ) -> ScreenSnapshot:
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
        native_targets = {
            node.node_id: node for node in native_observation.elements or ()
        }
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
                raw_tree = (native_observation.raw_state or {}).get("raw_a11y_tree")
                if package_name == IOS_SPRINGBOARD or (
                    isinstance(raw_tree, str) and "Home screen icons" in raw_tree
                ):
                    package_name = IOS_SPRINGBOARD
                    if not current_app or IOS_CLOCK.fullmatch(current_app):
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

        ui = ScreenView(
            elements=rows,
            phone_state=phone_state,
            focused_text=focused,
            focused_index=focused_index,
            geometry=geometry,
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

        def render(
            pixels: bytes, size: tuple[int, int] | None, use_normalized: bool | None
        ) -> bytes | None:
            size = size or model_size
            if size is None:
                return None
            if use_normalized is None:
                use_normalized = normalized
            return resize_image_to_dimensions_with_grid(
                pixels,
                *size,
                divisions=0 if use_normalized or input_size is None else 10,
            )

        return ScreenSnapshot(
            at=observation.timestamp,
            ui=ui.model_copy(update={"formatted_text": formatted}),
            _pixels=image,
            _render=render,
            _targets=tuple(native_targets[node.node_id] for node in targets),
            _first_index=first_index,
            _fingerprint=observation_fingerprint(native_observation, secrets=secrets),
            has_password_fields=(
                (
                    native_observation.focused_input is not None
                    and is_password_field(native_observation.focused_input)
                )
                or any(
                    is_password_field(node) for node in native_observation.all_elements
                )
            ),
        )
