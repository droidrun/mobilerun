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

    def __init__(self) -> None:
        super().__init__("recorded with an older Mobilerun; re-record it")


class MacroPreflightError(MacroError):
    """The file cannot be replayed as supplied; no action was dispatched."""


class MacroSecretError(MacroPreflightError):
    """Replay cannot resolve a safe credential reference."""


class MacroHandoffRefused(MacroError):
    """Replay stopped at a mismatch without exposing sensitive evidence."""

    value_safe = True

    def __init__(self, step_index: int, phase: MismatchPhase) -> None:
        self.step_index = step_index
        self.phase = phase
        super().__init__(
            f"Macro mismatch at step {step_index} ({phase}) with sensitive input; handoff refused"
        )


class MacroMismatch(MacroError, RuntimeError):
    """Replay stopped at a guard or action for an original macro row."""

    value_safe = True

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
