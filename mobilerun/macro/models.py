"""Persisted replay steps derived from run evidence."""

from typing import Literal

from mobilerun_core import Action
from pydantic import Field

from mobilerun.models.recording import Fingerprint, RecordedAction, RunStep


class MacroStep(RecordedAction):
    """One deterministic action with its original index and optional guards."""

    schema_version: Literal[2]
    i: int = Field(ge=1, strict=True)
    action: Action = Field(repr=False)
    before: Fingerprint | None = None
    after: Fingerprint | None = None
    note: str | None = Field(default=None, repr=False)
    target: str | None = Field(default=None, repr=False)

    @classmethod
    def from_run_step(cls, row: RunStep) -> "MacroStep":
        """Carry replay inputs and guards forward, without run-only evidence."""
        return cls(
            schema_version=row.schema_version,
            i=row.i,
            action=row.action,
            before=row.before,
            after=row.after,
            note=row.note,
            target=row.target,
        )
