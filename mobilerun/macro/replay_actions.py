"""Closed replay vocabulary and value-safe validation of persisted arguments."""

from mobilerun_core import DriverDevice
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from mobilerun.macro.errors import MacroPreflightError
from mobilerun.macro.models import MacroStep


class _Args(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class LegacyCredential(_Args):
    """Selectors written by the former vault.type_secret tool."""

    name: str
    package: str | None = None
    field: str | None = None
    unscoped: bool = False


class ExtensionCall(_Args):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}\.[A-Za-z_][A-Za-z0-9_]*$")
    arguments: dict[str, JsonValue]


# Only portable control actions. Opaque links, files, proxies and maintenance
# remain run evidence. Matching core method names are dispatched by the player.
_NATIVE = DriverDevice.native_actions()
_ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    **{
        name: _NATIVE[name].arguments
        for name in (
            "tap",
            "swipe",
            "drag",
            "type",
            "key",
            "start_app",
            "stop_app",
            "wait",
        )
    },
    "extension_call": ExtensionCall,
}


def is_replay_action(name: str) -> bool:
    """Whether this action name belongs to the macro replay vocabulary."""
    return name in _ARGUMENT_MODELS


def validate_action(step: MacroStep) -> BaseModel:
    """Check one action's vocabulary and exact JSON argument names/types."""
    name, inputs = step.action.name, step.action.arguments
    model = _ARGUMENT_MODELS.get(name)
    if model is None:
        raise MacroPreflightError(f"Unknown macro action at step {step.i}")
    try:
        arguments = model.model_validate(inputs)
    except ValidationError:
        pass
    else:
        # Default-only options can be in the recording. Do not replay a
        # cloud-only gesture or allow this portable action to erase app data.
        if not (
            (name == "swipe" and inputs.get("hold_ms", 0) != 0)
            or (name == "stop_app" and inputs.get("clear_data", False))
        ):
            return arguments
    raise MacroPreflightError(f"Invalid macro arguments at step {step.i}")
