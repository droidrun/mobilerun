"""Execute instructions on a device."""

from typing import Protocol, TypeVar

from mobilerun_core import AsyncDevice
from pydantic import BaseModel

from mobilerun.models import ExecutionResult
from mobilerun.models.billing import Billing
from mobilerun.models.results import ExpectationResult

T = TypeVar("T", bound=BaseModel)


class Tasks(Protocol):
    """Run an instruction with optional structured output and limits.

    See ``CloudTasks`` for the cloud-only billing override.
    """

    async def do(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]: ...


class CloudTasks(Tasks, Protocol):
    """Run chargeable cloud tasks with an optional per-call billing override."""

    async def do(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        billing: Billing | str | None = None,
    ) -> ExecutionResult[T]: ...

    async def expect(
        self,
        device: AsyncDevice,
        condition: str,
        *,
        timeout: float | None = None,
        billing: Billing | str | None = None,
    ) -> ExpectationResult: ...
