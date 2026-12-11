"""Task-local recording veto and actor attribution."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from mobilerun.models.recording import Actor

_policy: ContextVar[tuple[bool, Actor | None]] = ContextVar(
    "run_recording_policy", default=(True, None)
)


def recording_policy() -> tuple[bool, Actor | None]:
    """Read (enabled, actor override) for the current task."""
    return _policy.get()


@contextmanager
def recording_scope(*, enabled: bool = True, by: Actor | None = None) -> Iterator[None]:
    """Override the actor or suppress recording without lifting a parent veto."""
    parent_enabled, parent_actor = _policy.get()
    token = _policy.set(
        (parent_enabled and enabled, by if by is not None else parent_actor)
    )
    try:
        yield
    finally:
        _policy.reset(token)
