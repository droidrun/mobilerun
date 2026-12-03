"""Execute instructions on a device."""

from typing import Protocol, TypeVar

from mobilerun_core import AsyncDevice
from pydantic import BaseModel

from mobilerun.models import ExecutionResult

T = TypeVar("T", bound=BaseModel)


class Tasks(Protocol):
    """Run an instruction with optional structured output and limits."""

    async def do(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]: ...
