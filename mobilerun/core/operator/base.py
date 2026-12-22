"""Base interface for device operators."""

from abc import ABC
from collections.abc import Awaitable, Callable, Collection, Iterator, Sequence
from functools import partial
from inspect import isfunction
from typing import ClassVar, Self, TypeVar

from mobilerun_core import Device
from mobilerun_core.domains import Task
from pydantic import BaseModel

from mobilerun.core.extensions import (
    Extension,
    Tool,
    compile_tools,
    get_function_declaration,
)
from mobilerun.core.extensions.resources import _resource_tools
from mobilerun.core.operator.bindings import NATIVE_NAMES, BoundAction, bind_actions
from mobilerun.errors import (
    ExpectationFailed,
    ExpectationInconclusive,
    OperatorNotAvailable,
)
from mobilerun.errors.operators import ExtensionBindError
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

    def __init__(
        self,
        *,
        extensions: Sequence[object] | None = None,
    ) -> None:
        self._selection = tuple(extensions) if extensions is not None else None
        classic: list[Extension] = []
        resources: list[object] = []
        for item in self._selection or ():
            if isinstance(item, Extension):
                classic.append(item)
            else:
                resources.append(item)
        self._extensions = tuple(classic)
        self._resources = tuple(resources)
        self._default_native = extensions is None or (bool(classic) and not resources)
        self._selected_device: Device | None = None
        self._selected_actions: set[str] = set()
        self._device: Device | None = None
        namespace, self._context, self._needs_device = _resource_tools(
            self._resources, self._bound_device, self._select_device
        )
        self._needs_device = self._needs_device or self._selected_device is not None
        self._tools: tuple[Tool, ...] = ()
        self._recording_extensions = self._extensions
        if self._resources:
            if any(e.name == namespace.name for e in self._extensions):
                raise ValueError("Duplicate extensions namespace")
            self._recording_extensions = (*self._extensions, namespace)
            self._tools = compile_tools([namespace])

    def __copy__(self) -> Self:
        """Keep caller selections but rebuild device-injecting closures on the copy."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        if self._needs_device:
            Operator.__init__(clone, extensions=self._selection)
            # Rebuilding closures must not retarget a grant if a borrowed SDK handle changed.
            if (
                clone._recording_extensions[-1]._grant_ids
                != self._recording_extensions[-1]._grant_ids
            ):
                raise ExtensionBindError(
                    "Selected resource IDs changed since operator construction"
                )
        return clone

    def _select_device(self, device: Device, name: str | None) -> None:
        if self._selected_device is not None and self._selected_device is not device:
            raise ExtensionBindError("Select actions from a single device handle")
        if name is not None and name not in NATIVE_NAMES:
            raise TypeError("Method is outside the native action set")
        self._selected_device = device
        self._selected_actions.update(NATIVE_NAMES if name is None else (name,))

    def bound_actions(
        self,
        device: Device,
        *,
        native_names: Collection[str] | None,
        tools_supplied: bool,
        wait_duration: float,
    ) -> Iterator[BoundAction]:
        """Bind supported native grants after preflight, in native action order."""
        if self._needs_device and self._bound_device() is not device:
            raise ExtensionBindError("Resources are bound to a different device")
        if native_names is None:
            native_names = (
                NATIVE_NAMES if self._default_native and not tools_supplied else ()
            )
        return bind_actions(
            device,
            self._selected_actions.union(native_names),
            wait_duration=wait_duration,
        )

    def _bound_device(self) -> Device:
        if self._device is None:
            raise ExtensionBindError("Run preflight before using a device-bound tool")
        return self._device

    def _bind_resources(self, device: Device) -> None:
        if self._selected_device is not None and self._selected_device is not device:
            raise ExtensionBindError("Resources select a different device")
        if self._needs_device:
            if self._device is not None and device is not self._device:
                raise ExtensionBindError("Resources are bound to a different device")
            self._device = device

    @property
    def selection(self) -> tuple[object, ...] | None:
        """Original inputs in order, or None when no selection was supplied."""
        return self._selection

    @property
    def resources(self) -> tuple[object, ...]:
        """Borrowed selections other than Extension instances, in input order."""
        return self._resources

    @property
    def extensions(self) -> tuple[Extension, ...]:
        """Borrowed extensions and the namespace used to record resource calls."""
        return self._recording_extensions

    def tools(self) -> tuple[Tool, ...]:
        """Compile operator-visible tools; expand atomics once per call."""
        return (*compile_tools(self._extensions), *self._tools)

    def blocked_sends(self) -> frozenset[str]:
        """Return canonical send names that require host authorization."""
        sends: set[str] = set()
        for owner in self.extensions:
            if not (owner._resource_device is not None or owner.cloud_native):
                continue
            sends.update(
                f"{owner.name}.{name}"
                for name in ("send", "mailbox_send", "phone_number_send")
            )
            for base in type(owner).__mro__:
                send = vars(base).get("send")
                if (
                    isfunction(send)
                    and (decl := get_function_declaration(send)) is not None
                ):
                    sends.add(f"{owner.name}.{decl.name}")
        return frozenset(sends)

    async def context(self) -> tuple[ContextItem, ...]:
        """Collect extension context without changing resource ownership."""
        items: list[ContextItem] = []
        for extension in self.extensions:
            items.extend(await extension.context())
        return (*items, *self._context)

    async def run(
        self,
        *,
        device: Device,
        task: str,
        output_schema: type[BaseModel] | None = None,
        max_steps: int | None = None,
        execution_timeout: float | None = None,
    ) -> Task:
        """Start the task and return its handle. Call wait() on it for the result."""
        from .tasks import Tasks

        return await Tasks(device=device, agent=self).run(
            task=task,
            output_schema=output_schema,
            max_steps=max_steps,
            execution_timeout=execution_timeout,
        )

    async def do(
        self,
        device: Device,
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
        self, device: Device, condition: str, *, timeout: float | None = None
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

    def preflight(self, device: Device) -> None:
        """Validate extensions and the operator before executing on a device."""
        for extension in self.extensions:
            extension.check_bind(device)
        self.check(device)
        self._bind_resources(device)

    def check(self, device: Device) -> None:  # noqa: B027
        """Validate a pairing before use."""

    async def _execute(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        """Implementation hook for subclasses; callers should use ``do``."""
        raise OperatorNotAvailable(
            f"No operator implementation for {type(device).__name__}. Choose a concrete operator, "
            "e.g. MobilerunAgent() from the mobilerun-agents add-on "
            "(from mobilerun_agents import MobilerunAgent)."
        )
