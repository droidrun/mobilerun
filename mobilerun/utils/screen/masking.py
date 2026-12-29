"""Mask credential and password content in framework-owned observations."""

from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO
from math import ceil, floor, isfinite
from typing import Any

from mobilerun_core import Element, Observation, Secret
from mobilerun_core.domains import DictCredentials, masking_secrets
from PIL import Image, ImageDraw

from mobilerun.utils.credentials.resources import is_credential, resource_owner


def selected_secrets(resources: Sequence[object]) -> tuple[Secret, ...]:
    """Collect values Core already holds for the selected resources."""
    return tuple(
        secret for item in resources for secret in masking_secrets(resource_owner(item))
    )


def masking_resources(resources: Sequence[object], *, mask: bool) -> tuple[object, ...]:
    """Freeze the capture inputs and reject unavailable credential values before observation."""
    selected = tuple(resources)
    if mask:
        for resource in selected:
            item = resource_owner(resource)
            if (
                not isinstance(item, DictCredentials)
                and is_credential(item)
                and not masking_secrets(item)
            ):
                raise ValueError(
                    "Screen masking requires credential values held in memory. "
                    "Store the value in DictCredentials or turn masking off."
                )
    return selected


def is_password_field(node: Element) -> bool:
    """Detect native password flags, iOS secure fields and Android input types."""
    if node.password or "securetextfield" in (node.class_name or "").lower():
        return True
    native = (getattr(node, "raw", None) or {}).get("inputType")
    if not isinstance(native, (int, str)):
        return False
    try:
        input_type = int(native, 0) if isinstance(native, str) else native
    except ValueError:
        return False
    return input_type & 0xFFF in (0x81, 0x91, 0xE1, 0x12)


def mask_observation(
    observation: Observation, secrets: tuple[Secret, ...]
) -> Observation:
    """Mask sensitive fields and their image bounds without modifying native targets."""
    values = {value for secret in secrets if (value := secret.reveal())}
    fields = ("text", "content_description", "hint", "label", "value", "placeholder")
    nodes = observation.all_elements
    focus = observation.focused_input
    password_ids = {
        node.node_id
        for node in (*nodes, *((focus,) if focus is not None else ()))
        if is_password_field(node)
    }
    secure_ids = {
        node.node_id
        for node in nodes
        if any(node.node_id[: len(parent)] == parent for parent in password_ids)
    }
    for node in nodes:
        if node.node_id in secure_ids:
            values.update(
                text for name in ("text", "value") if (text := getattr(node, name))
            )
    if focus is not None and focus.node_id in password_ids and observation.focused_text:
        values.add(observation.focused_text)

    def contains_secret(text: str | None) -> bool:
        return bool(text and any(value in text for value in values))

    masked_ids = set()
    bounds = []
    projected = {}
    metadata = ("class_name", "resource_id", "package_name")
    for node in nodes:
        sensitive = node.node_id in secure_ids or any(
            contains_secret(getattr(node, name)) for name in (*fields, *metadata)
        )
        changes: dict[str, Any] = {
            name: "***" for name in metadata if contains_secret(getattr(node, name))
        }
        if sensitive:
            masked_ids.add(node.node_id)
            if node.bounds is not None:
                bounds.append(node.bounds)
            changes.update(
                {
                    name: "***" if getattr(node, name) else getattr(node, name)
                    for name in fields
                }
            )
        if node.node_id in password_ids:
            changes["password"] = True
        # A legacy node's raw payload can contain unmasked child nodes.
        if hasattr(node, "raw"):
            changes["raw"] = None
        projected[node.node_id] = replace(node, **changes)
    focused_text = observation.focused_text
    sensitive_focus = contains_secret(focused_text) or (
        focus is not None and focus.node_id in password_ids
    )
    image = observation.screenshot if observation.tree_present else None
    if sensitive_focus and (focus is None or focus.node_id not in masked_ids):
        image = None
    if image is not None and masked_ids:
        try:
            if len(bounds) != len(masked_ids):
                raise ValueError("Masked node has no bounds")
            with Image.open(BytesIO(image)) as source:
                picture = source.copy()
            width, height = picture.size
            if observation.geometry.input_size is None:
                raise ValueError("Missing input geometry")
            ui_width, ui_height = observation.geometry.input_size
            if min(ui_width, ui_height) <= 0:
                raise ValueError("Invalid input geometry")
            draw = ImageDraw.Draw(picture)
            for left, top, right, bottom in bounds:
                if (
                    not all(map(isfinite, (left, top, right, bottom)))
                    or left >= right
                    or top >= bottom
                    or right <= 0
                    or bottom <= 0
                    or left >= ui_width
                    or top >= ui_height
                ):
                    raise ValueError("Invalid masked bounds")
                draw.rectangle(
                    (
                        floor(left * width / ui_width),
                        floor(top * height / ui_height),
                        ceil(right * width / ui_width) - 1,
                        ceil(bottom * height / ui_height) - 1,
                    ),
                    fill="black",
                )
            output = BytesIO()
            picture.save(output, format="PNG")
            image = output.getvalue()
        except (
            OSError,
            SyntaxError,
            ValueError,
            OverflowError,
            Image.DecompressionBombError,
        ):
            image = None
    if (focus is not None and focus.node_id in masked_ids) or sensitive_focus:
        focused_text = "***"
    phone = observation.phone_state
    if phone is not None:
        masked_fields: dict[str, Any] = {
            name: "***"
            for name in ("current_app", "package_name", "activity_name")
            if contains_secret(getattr(phone, name))
        }
        phone = replace(phone, **masked_fields)
    return replace(
        observation,
        elements=(
            tuple(projected[node.node_id] for node in observation.elements)
            if observation.elements is not None
            else None
        ),
        ime_elements=(
            tuple(projected[node.node_id] for node in observation.ime_elements)
            if observation.ime_elements is not None
            else None
        ),
        focused_input=projected.get(focus.node_id) if focus is not None else None,
        focused_app=(
            "***"
            if contains_secret(observation.focused_app)
            else observation.focused_app
        ),
        phone_state=phone,
        focused_text=focused_text,
        raw_state=None,
        screenshot=image,
    )
