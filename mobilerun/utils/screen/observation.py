"""Project native observations into recording UI data."""

from mobilerun_core import Observation
from pydantic import JsonValue


def observation_ui(observation: Observation) -> dict[str, JsonValue]:
    """Project typed state only: raw transport payloads may repeat secure values."""
    phone = observation.phone_state
    phone_state: dict[str, JsonValue] = {
        "packageName": (phone.package_name if phone else None),
        "activityName": (phone.activity_name if phone else None),
        "currentApp": observation.focused_app,
        "keyboardVisible": (phone.keyboard_visible if phone else None),
        "editable": (phone.editable if phone else None),
    }
    nodes: list[JsonValue] = [
        {
            "className": node.class_name,
            "resourceId": node.resource_id,
            "packageName": node.package_name,
            "text": node.text,
            "label": node.label,
            "value": node.value,
            "hint": node.hint,
            "placeholder": node.placeholder,
            "contentDescription": node.content_description,
            "bounds": list(node.bounds) if node.bounds else None,
            "isFocused": node.focused,
            "isEditable": node.editable,
            "isPassword": node.password,
        }
        for node in observation.elements or ()
    ]
    return {
        "phone_state": phone_state,
        "elements": nodes if observation.tree_present else None,
        "focused_text": observation.focused_text,
    }
