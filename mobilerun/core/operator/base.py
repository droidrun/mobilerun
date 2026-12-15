"""Base interface for device operators."""

from abc import ABC
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import ClassVar, TypeVar

from mobilerun_core import AsyncDevice
from pydantic import BaseModel

from mobilerun.core.extensions import Extension, Tool, compile_tools
from mobilerun.errors import (
    ExpectationFailed,
    ExpectationInconclusive,
    OperatorNotAvailable,
)
from mobilerun.models.context import ContextItem
from mobilerun.models.results import (
    ExecutionResult,
    ExpectationResult,
    ExpectationVerdict,
)
from mobilerun.utils.prompts import PromptLoader, load_prompt_text

T = TypeVar("T", bound=BaseModel)


class Operator(ABC):  # noqa: B024 - the base implementation deliberately raises
    """Execute tasks on a caller-supplied device with borrowed extensions.

    ``is_cloud`` indicates eligibility for hosted Mobilerun scripts.
    """

    is_cloud: ClassVar[bool] = False

    def __init__(self, *, extensions: Sequence[Extension] = ()) -> None:
        self._extensions = tuple(extensions)

    @property
    def extensions(self) -> tuple[Extension, ...]:
        """Borrowed extension instances, in caller-provided order."""
        return self._extensions

    def tools(self) -> tuple[Tool, ...]:
        """Compile operator-visible tools; expand atomics once per call."""
        return compile_tools(self.extensions)

    async def context(self) -> tuple[ContextItem, ...]:
        """Collect extension context without changing resource ownership."""
        items: list[ContextItem] = []
        for extension in self.extensions:
            items.extend(await extension.context())
        return tuple(items)

    async def do(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        """Validate the device pairing and execute an instruction."""
        self.preflight(device)
        return await self._execute(
            device, instruction, output=output, max_steps=max_steps, timeout=timeout
        )

    async def expect(
        self, device: AsyncDevice, condition: str, *, timeout: float | None = None
    ) -> ExpectationResult:
        """Verify a condition, distinguishing a negative verdict from no verdict."""
        return await self._expect(
            condition,
            partial(self.do, device, output=ExpectationVerdict, timeout=timeout),
        )

    @staticmethod
    async def _expect(
        condition: str,
        execute: Callable[[str], Awaitable[ExecutionResult[ExpectationVerdict]]],
    ) -> ExpectationResult:
        instruction = PromptLoader.render_template(
            load_prompt_text("devices/expect.jinja2"), {"condition": condition}
        )
        task = await execute(instruction)
        if not task.success or task.output is None:
            raise ExpectationInconclusive(condition, task)
        result = ExpectationResult(
            passed=task.output.passed,
            condition=condition,
            reason=task.output.reason,
            task=task,
        )
        if not result.passed:
            raise ExpectationFailed(result)
        return result

    def preflight(self, device: AsyncDevice) -> None:
        """Validate extensions and the operator before executing on a device."""
        for extension in self.extensions:
            extension.check_bind(device)
        self.check(device)

    def check(self, device: AsyncDevice) -> None:  # noqa: B027
        """Validate a pairing before use."""

    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        """Implementation hook for subclasses; callers should use ``do``."""
        raise OperatorNotAvailable(
            f"No operator implementation for {type(device).__name__}. Choose a concrete operator, "
            "e.g. AgentOperator() from the mobilerun-agents add-on "
            "(from mobilerun_agents import AgentOperator)."
        )
