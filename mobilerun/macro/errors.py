"""Errors for building and playing deterministic macros."""

from typing import Literal

from mobilerun.errors.base import MobilerunError
from mobilerun.macro.models import MacroStep
from mobilerun.models import Fingerprint

MismatchPhase = Literal["before", "action", "after"]


class MacroError(MobilerunError):
    """Base error for macro operations."""


class OlderMacroError(MacroError):
    """A stored run or macro does not use the current row schema."""

    def __init__(self, schema: object = None) -> None:
        if type(schema) is int and schema == 2:
            message = "This recording uses schema 2 (masked values); record it again with this version."
        else:
            message = "This recording uses an unsupported schema; record it again with this version."
        super().__init__(message)


class MacroPreflightError(MacroError):
    """The file cannot be replayed as supplied; no action was dispatched."""


class MacroSecretError(MacroPreflightError):
    """Replay cannot resolve a safe credential reference."""


class MacroMissingExtension(MacroError):
    """A selected step needs an extension the caller did not supply."""

    def __init__(self, step_id: int, tool_name: str) -> None:
        extension, _, method = tool_name.partition(".")
        required = (
            "credentials extension"
            if method == "type_secret"
            else f"'{extension}' extension"
        )
        super().__init__(
            f"Step {step_id} used extension '{extension}' ({tool_name}), which was not provided; "
            f"cannot replay. Pass the {required} to replay it."
        )


class MacroMismatch(MacroError, RuntimeError):
    """Replay stopped at a guard or action for an original macro row."""

    def __init__(
        self,
        step: MacroStep,
        phase: MismatchPhase,
        observed: Fingerprint | None,
    ) -> None:
        self.step = step
        self.phase = phase
        self.observed = observed
        super().__init__(f"Macro mismatch at step {step.i} ({phase})")
