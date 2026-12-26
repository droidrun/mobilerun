"""Shared metadata, action outcomes, and screen evidence for recorded runs."""

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from mobilerun_core import Action
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    model_serializer,
    model_validator,
)

RunKind = Literal["recording", "macro_replay", "agent"]
RECORDING_SCHEMA_VERSION: Literal[3] = 3
RunStatus = Literal["running", "succeeded", "failed", "cancelled"]
Actor = Literal["human", "script", "macro", "agent"]


def _utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


_UtcDatetime = Annotated[AwareDatetime, AfterValidator(_utc)]
_StepIndex = Annotated[int, Field(ge=1, strict=True)]


class _RunValue(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        revalidate_instances="always",
        hide_input_in_errors=True,
    )


_ACTION_NAME: TypeAdapter[str] = TypeAdapter(Annotated[str, Field(min_length=1)])
_ACTION_ARGUMENTS = TypeAdapter(dict[str, JsonValue])
_ACTION_STARTED_AT: TypeAdapter[datetime | None] = TypeAdapter(_UtcDatetime | None)


class RecordedAction(_RunValue):
    """Shared schema-3 action encoding for run and macro rows.

    The action's timestamp is the row's ``started_at``; rows without one load as None.
    """

    @model_validator(mode="before")
    @classmethod
    def decode_action(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        fields = dict(value)
        raw = fields.get("action")
        started_at = fields.get("started_at")
        if "started_at" not in cls.model_fields:
            fields.pop("started_at", None)
        if isinstance(raw, Action):
            name, arguments = raw.name, raw.arguments
            started_at = started_at or raw.started_at
        elif isinstance(raw, str) and "args" in fields:
            name, arguments = raw, fields.pop("args")
        else:
            raise ValueError("Expected an Action or flat schema-3 action and args")
        name = _ACTION_NAME.validate_python(name)
        scope: Literal["extension", "device", "tool"] = "device"
        if name == "extension_call":
            scope = "extension"
        elif name == "tool_call":
            scope = "tool"
        if isinstance(raw, Action) and raw.scope != scope:
            raise ValueError("Action scope cannot be represented in schema 3")
        fields["action"] = Action(
            name,
            _ACTION_ARGUMENTS.validate_python(arguments),
            scope,
            _ACTION_STARTED_AT.validate_python(started_at),
        )
        return fields

    @model_serializer(mode="wrap")
    def encode_action(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        flat = {}
        for key, value in handler(self).items():
            if key != "action":
                flat[key] = value
            else:
                if "name" in value:
                    flat["action"] = value["name"]
                if "arguments" in value:
                    flat["args"] = value["arguments"]
                if value.get("started_at") is not None:
                    flat.setdefault("started_at", value["started_at"])
        return flat


class DeviceInfo(_RunValue):
    """Version-2 run file identity, not the live device descriptor."""

    platform: str
    identifier: str


class Fingerprint(_RunValue):
    """Stable screen identity without bounds or visible text."""

    app: str | None
    activity: str | None
    elements: tuple[str, ...]


class RunRecord(_RunValue):
    """Metadata and lifecycle status for one recording directory."""

    schema_version: Literal[3]
    run_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    kind: RunKind
    source_macro: str | None = None
    device: DeviceInfo
    started_at: _UtcDatetime
    finished_at: _UtcDatetime | None = None
    status: RunStatus = "running"
    failed_step: _StepIndex | None = None


class RunStep(RecordedAction):
    """One dispatched action, including unsuccessful outcomes."""

    schema_version: Literal[3]
    i: _StepIndex
    started_at: _UtcDatetime
    finished_at: _UtcDatetime
    action: Action = Field(repr=False)
    ok: bool = Field(strict=True)
    result: JsonValue = None
    error: str | None = None
    before: Fingerprint | None = None
    after: Fingerprint | None = None
    note: str | None = None
    unserializable_args: list[str] = Field(default_factory=list)
    target: str | None = None
    by: Actor
    screens: (
        dict[Literal["before", "after"], dict[Literal["json", "png"], str]] | None
    ) = None
