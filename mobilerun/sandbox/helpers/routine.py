"""Register a routine on the optional worker runtime."""

from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def routine(func: Callable[P, R]) -> Callable[P, R]:
    """Register a synchronous or asynchronous routine with upstream's runner.

    Use ``ctx.device()`` for the upstream synchronous device when needed.
    """
    from .._runtime import script

    return script(func)
