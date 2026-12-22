"""Stable screen identity without bounds or visible text."""

from pydantic import BaseModel, ConfigDict


class Fingerprint(BaseModel):
    """Stable screen identity without bounds or visible text."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        revalidate_instances="always",
        hide_input_in_errors=True,
    )

    app: str | None
    activity: str | None
    elements: tuple[str, ...]
