import pytest
from mobilerun_core import Action

from mobilerun.macro.errors import MacroPreflightError
from mobilerun.macro.models import MacroStep
from mobilerun.macro.replay_actions import validate_action


def test_literal_marker_text_is_a_valid_type_argument():
    step = MacroStep(
        schema_version=3, i=1, action=Action("type", {"text": "***"}, "device")
    )
    assert validate_action(step).model_dump()["text"] == "***"


def test_replay_accepts_recorded_native_defaults():
    swipe = MacroStep(
        schema_version=3,
        i=1,
        action=Action(
            "swipe",
            {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "ms": None, "hold_ms": 0},
            "device",
        ),
    )
    stop = MacroStep(
        schema_version=3,
        i=2,
        action=Action(
            "stop_app",
            {"app_id": "example.app", "clear_data": False},
            "device",
        ),
    )
    assert validate_action(swipe).model_dump()["hold_ms"] == 0
    assert validate_action(stop).model_dump()["clear_data"] is False


@pytest.mark.parametrize(
    ("action", "args"),
    [
        ("swipe", {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "hold_ms": 10}),
        ("stop_app", {"app_id": "example.app", "clear_data": True}),
        ("open_deep_link", {"deep_link": "https://example.invalid"}),
    ],
)
def test_replay_keeps_portability_and_approval_restrictions(action, args):
    with pytest.raises(MacroPreflightError):
        validate_action(
            MacroStep(schema_version=3, i=1, action=Action(action, args, "device"))
        )
