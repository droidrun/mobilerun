"""Value-safe summaries of device actions and cloud task progress."""

import json
import logging
from collections.abc import Mapping

from mobilerun.logs.handlers import VERBOSE

logger = logging.getLogger("mobilerun.actions")

_TYPING_SUMMARY = "type <redacted>"
_ACTIONS = {
    "tap": "tap",
    "tap_element": "tap element",
    "swipe": "swipe",
    "drag": "drag",
    "type": _TYPING_SUMMARY,
    "type_secret": _TYPING_SUMMARY,
    "key": "button",
    "wait": "wait",
    "start_app": "open app",
    "stop_app": "stop app",
    "install_app": "install app",
    "uninstall_app": "uninstall app",
    "open_deep_link": "open deep link",
    "push_file": "push file",
    "delete_file": "delete file",
    "set_location": "set location",
    "reset_location": "reset location",
    "set_timezone": "set timezone",
    "set_locale": "set locale",
    "set_clipboard": "set clipboard <redacted>",
    "set_proxy": "set proxy",
    "clear_proxy": "clear proxy",
    "recover_portal": "recover Portal",
    "disable_portal_keyboard": "disable Portal keyboard",
    "extension_call": "extension call",
}

# The task service emits agent tool names, not just native device verbs.
_TASK_ALIASES = {
    "click": "tap",
    "click_at": "tap",
    "click_area": "tap",
    "system_button": "key",
    "press_button": "key",
    "type_text": "type",
    "type_text_direct": "type",
    "input_text": "type",
    "open_app": "start_app",
    "open_bundle_id": "start_app",
}
_TASK_ONLY_ACTIONS = {
    "long_press": "long press",
    "long_press_at": "long press",
    "complete": "done",
}
_SENSITIVE_FIELDS = {"text", "password", "secret", "token", "credential"}


def _point(x: object, y: object) -> str | None:
    if type(x) in (int, float) and type(y) in (int, float):
        return f"({x}, {y})"
    return None


def format_action(name: str, args: Mapping[str, object]) -> str | None:
    """Summarize a core hook or recording row without rendering opaque values."""
    summary = _ACTIONS.get(name)
    if name == "tap":
        point = _point(args.get("x"), args.get("y"))
        if point is not None:
            return f"tap {point}"
    if name == "key":
        key = args.get("name_or_code")
        if type(key) is str and key in ("home", "back", "enter"):
            return f"button {key}"
    return summary


def action_line(device: str | None, source: str, step: int, action: str) -> str:
    """Format a line from a safe device label and preformatted action summary."""
    label = device or "unknown"
    if source == "agent" and not logger.isEnabledFor(VERBOSE):
        return f"{label} · step {step}  {action}"
    return f"{label:<13} · {source:<5} · step {step}  {action}"


def cloud_progress(data: str | bytes | bytearray) -> tuple[str, int | None] | None:
    """Return a safe action summary and step, or None for non-action events."""
    try:
        payload = json.loads(data)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    action = payload.get("action", payload.get("tool_name", payload.get("action_name")))
    args = payload.get("tool_args", payload.get("args", payload.get("parameters", {})))
    if isinstance(action, dict):
        args = action.get("args", action.get("parameters", args))
        action = action.get("name", action.get("type"))
    if not isinstance(action, str):
        return None
    args = args if isinstance(args, dict) else {}
    name = _TASK_ALIASES.get(action, action)
    summary = _TASK_ONLY_ACTIONS.get(name) or format_action(
        name,
        (
            {"name_or_code": args.get("button")}
            if name == "key" and action != "key"
            else args
        ),
    )
    if summary is None:
        return None
    if name in {"tap", "long_press", "long_press_at"}:
        index, coordinate = args.get("index"), args.get("coordinate")
        target = (
            f"#{index}" if type(index) is int else _point(args.get("x"), args.get("y"))
        )
        if target is None and isinstance(coordinate, list) and len(coordinate) == 2:
            target = _point(*coordinate)
        if target is not None:
            summary = f"{_TASK_ONLY_ACTIONS.get(name, 'tap')} {target}"
    if _SENSITIVE_FIELDS.intersection(args) and not summary.endswith("<redacted>"):
        summary += " <redacted>"
    step = payload.get("step_number", payload.get("step"))
    return summary, step if type(step) is int and step > 0 else None
