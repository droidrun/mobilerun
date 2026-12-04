"""Render model-facing screen elements in the established indexed syntax."""

from pydantic import JsonValue

from mobilerun.models.screen import ScreenView
from mobilerun.utils.prompts import load_prompt_text

_SCREENSHOT_GUIDANCE = load_prompt_text("state/screenshot_only_guidance.md")


def format_screen(view: ScreenView, *, legacy_ios: bool) -> str:
    """Render typed bounds as text only at the prompt boundary."""
    geometry = view.geometry
    note = " (normalized [0-1000])" if geometry.normalized else ""
    if legacy_ios:
        lines = [
            f"Current UI elements{note}:",
            "'index. className: text - bounds(x1,y1,x2,y2)':",
        ]
    else:
        lines = ["**Current Phone State:**"]
        app = view.phone_state.get("currentApp")
        package = view.phone_state.get("packageName")
        if app and package:
            lines.append(f"• **App:** {app} ({package})")
        elif app or package:
            lines.append(f"• **App:** {app or package}")
        keyboard: JsonValue = view.phone_state.get(
            "keyboardVisible", view.phone_state.get("isEditable")
        )
        lines.extend(
            [
                f"• **Keyboard:** {'Visible' if keyboard is True else 'Hidden'}",
                f"• **Focused Element:** '{view.focused_text}'",
                "",
                f"Current Clickable UI elements{note}:",
                "'index. className: resourceId; checkedState, text - bounds(x1,y1,x2,y2)':",
            ]
        )

    for row in view.elements:
        parts = [f"{row.index}."]
        short_class = row.class_name.rsplit(".", 1)[-1]
        if view.opaque:
            parts.append("***")
        elif legacy_ios:
            parts.append(f"{short_class or 'Unknown'}:")
            if row.label:
                parts.append(row.label)
        else:
            if short_class:
                parts.append(f"{short_class}:")
            if details := [
                f'"{value}"' for value in (row.resource_id, row.label) if value
            ]:
                parts.append(", ".join(details))
            if row.checked is not None:
                parts.append(f"; isChecked={row.checked}")
        if (bounds := geometry.project_bounds(row.bounds)) is not None:
            parts.append(f"- ({','.join(map(str, bounds))})")
        lines.append(" ".join(parts))
    if not view.elements:
        lines.append("No UI elements found")
    return "\n".join(lines)


def format_screenshot_only(size: tuple[int, int] | None, normalized: bool) -> str:
    """Explain how to target a screen without indexed elements."""
    title = "Screenshot-only mode is active. There is no accessibility tree or element index list."
    if size is None:
        return title + " No screenshot was requested."
    if normalized:
        return (
            f"{title} Inspect the screenshot and use coordinate actions in normalized coordinates: "
            "both axes run from 0 to 1000 across the screenshot, whatever the image size, so "
            "(0,0) is top-left, (500,500) is the center and (1000,1000) is bottom-right. "
            f"{_SCREENSHOT_GUIDANCE}"
        )
    width, height = size
    return (
        f"{title} Inspect the screenshot and use coordinate actions in the screenshot pixel "
        "coordinates shown to the model. The screenshot includes a coordinate grid for visual "
        "reference; use the underlying screenshot pixel coordinates, not grid-cell numbers. "
        f"The screenshot shown to the model is {width}x{height}; (0,0) is top-left and "
        f"({width - 1},{height - 1}) is bottom-right. {_SCREENSHOT_GUIDANCE}"
    )
