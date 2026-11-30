"""Bridge synchronous sandbox calls to async orchestration."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def run_sync(operation: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Reject a running loop before constructing the coroutine."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "The synchronous sandbox API cannot run inside an active event loop"
        )
    return asyncio.run(operation())
