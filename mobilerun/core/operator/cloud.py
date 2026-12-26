"""Cloud task operator and device pairing validation."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import shlex
from collections.abc import Callable, Sequence
from contextlib import aclosing
from functools import partial
from typing import Any, TypeVar, cast

from mobilerun_core import Device
from mobilerun_core.domains import NotCloudResolvable, ResourceRef, ref
from mobilerun_core.domains.cloud import CloudClient
from pydantic import BaseModel, ValidationError

from mobilerun.clients.cloud.resources.tasks import Credential, TaskRunParams, Tasks
from mobilerun.config.settings import get_settings
from mobilerun.core.extensions import Extension
from mobilerun.errors import CloudTaskTimeout, OperatorNotSupported
from mobilerun.errors.base import InvalidParameter
from mobilerun.logs.actions import action_line, cloud_progress
from mobilerun.logs.actions import logger as action_logger
from mobilerun.models.results import (
    ExecutionResult,
    ExpectationResult,
    ExpectationVerdict,
)

from .base import Operator
from .helpers.selection import select_tools

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


class CloudAgentOperator(Operator):
    """Submit tasks for an existing cloud phone, optionally using a borrowed client."""

    is_cloud = True

    def __init__(
        self,
        *,
        client: CloudClient | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        tools: Sequence[object] | None = None,
        extensions: Sequence[object] | None = None,
        on_task_started: Callable[[str], None] | None = None,
        on_task_warning: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(tools=select_tools(tools, extensions, stacklevel=3))
        self._on_task_started = on_task_started
        self._on_task_warning = on_task_warning
        self._tasks = Tasks(client=client, api_key=api_key, base_url=base_url)

    def preflight(self, device: Device) -> None:
        """Check the pairing without requiring native verbs for the remote agent."""
        self.check(device)
        self._bind_resources(device)
        for extension in self.extensions:
            extension.check_bind(device, native=False)

    def check(self, device: Device) -> None:
        if device.info().backend != "cloud":
            raise OperatorNotSupported(
                "The supplied device is not a cloud device. "
                "Use an operator from mobilerun-agents for local LLM tasks."
            )
        if self.selection == ():
            raise OperatorNotSupported(
                "Cloud tasks cannot use an empty selection. "
                "Omit tools to use the default actions."
            )
        local = [
            extension.name
            for extension in self.extensions
            if not extension.cloud_native
        ]
        if local:
            raise OperatorNotSupported(
                f"Cloud tasks cannot use non-cloud-native extensions: {', '.join(local)}. "
                "Omit them or use an operator from mobilerun-agents."
            )

    async def do(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        llm_model: str | None = None,
        vision: bool | None = None,
        reasoning: bool | None = None,
        execution_timeout: int | None = None,
    ) -> ExecutionResult[T]:
        """Validate the device and submit a task."""
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout < 0
        ):
            raise InvalidParameter("timeout", "use a non-negative finite number")
        self.preflight(device)
        return await self._execute(
            device,
            instruction,
            output=output,
            max_steps=max_steps,
            timeout=timeout,
            llm_model=llm_model,
            vision=vision,
            reasoning=reasoning,
            execution_timeout=execution_timeout,
        )

    async def expect(
        self,
        device: Device,
        condition: str,
        *,
        timeout: float | None = None,
        llm_model: str | None = None,
        vision: bool | None = None,
        reasoning: bool | None = None,
        execution_timeout: int | None = None,
    ) -> ExpectationResult:
        """Verify a condition using a cloud task."""
        return await self._expect(
            condition,
            partial(
                self.do,
                device,
                output=ExpectationVerdict,
                timeout=timeout,
                llm_model=llm_model,
                vision=vision,
                reasoning=reasoning,
                execution_timeout=execution_timeout,
            ),
        )

    async def _execute(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        llm_model: str | None = None,
        vision: bool | None = None,
        reasoning: bool | None = None,
        execution_timeout: int | None = None,
    ) -> ExecutionResult[T]:
        if await self._resource_refs(device):
            raise OperatorNotSupported(
                "This operator cannot submit selected resources to cloud tasks. "
                "Use a local operator for resource handles."
            )
        credentials = await self._legacy_credentials()
        params: TaskRunParams = {"device_id": device.id, "task": instruction}
        if output is not None:
            params["output_schema"] = output.model_json_schema()
        if max_steps is not None:
            params["max_steps"] = max_steps
        if llm_model is not None:
            params["llm_model"] = llm_model
        if vision is not None:
            params["vision"] = vision
        if reasoning is not None:
            params["reasoning"] = reasoning
        if execution_timeout is not None:
            params["execution_timeout"] = execution_timeout
        if credentials:
            params["credentials"] = credentials

        settings = get_settings()
        timeout = (
            settings.MOBILERUN_CLOUD_TASK_TIMEOUT_SECONDS
            if timeout is None
            else timeout
        )
        if type(execution_timeout) is int:
            timeout = max(
                timeout,
                execution_timeout
                + settings.MOBILERUN_CLOUD_TASK_RESPONSE_MARGIN_SECONDS,
            )
        task_id = "unknown"
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                response = await self._tasks.run(**params)
                task_id = response.id
                if self._on_task_started is not None:
                    self._on_task_started(task_id)
                try:
                    step_count = 0
                    async with aclosing(self._tasks.progress(task_id)) as lines:
                        async for line in lines:
                            if line.startswith("data:") and (
                                parsed := cloud_progress(line[5:].strip())
                            ):
                                action, step = parsed
                                step_count += 1
                                action_logger.info(
                                    "%s",
                                    action_line(
                                        device.id[:8] or "unknown",
                                        "task",
                                        step or step_count,
                                        action,
                                    ),
                                )
                except Exception:
                    # Streaming is optional; status is authoritative.
                    logger.warning("Cloud task progress unavailable; polling status")
                while True:
                    state = await self._tasks.status(task_id)
                    if state.terminal:
                        break
                    await asyncio.sleep(
                        settings.MOBILERUN_CLOUD_TASK_POLL_INTERVAL_SECONDS
                    )

                success = bool(state.succeeded)
                answer = state.message
                parsed_output = None
                if output is not None and state.output is not None:
                    try:
                        parsed_output = output.model_validate(state.output)
                    except ValidationError as exc:
                        success = False
                        answer = str(exc)
                result_type: type[ExecutionResult[T]] = (
                    cast(
                        type[ExecutionResult[T]],
                        ExecutionResult.__class_getitem__(output),
                    )
                    if output is not None
                    else ExecutionResult
                )
                return result_type(
                    success=success,
                    answer=answer,
                    output=parsed_output,
                    steps=state.steps,
                    task_id=task_id,
                    device=type(device).__name__,
                )
        except (TimeoutError, asyncio.CancelledError, KeyboardInterrupt) as exc:
            # A request timeout does not mean the overall wait deadline expired.
            timed_out = isinstance(exc, TimeoutError)
            if timed_out and not deadline.expired():
                raise
            cancellation = await self._stop(task_id)
            if not timed_out:
                raise
            if cancellation is not None:
                raise cancellation from None
            raise CloudTaskTimeout(
                operation="Run cloud task",
                code="task_timeout",
                resource_id=task_id,
                timeout=timeout,
            ) from exc

    async def _resource_refs(self, device: Device) -> list[ResourceRef[Any]]:
        """Resolve selected and extension resources in first-seen order."""

        def is_operation(value: Any) -> bool:
            return inspect.isroutine(value) or isinstance(value, partial)

        resources: list[Any] = []
        for selected in self.selection or ():
            if isinstance(selected, Extension):
                resources.extend(await selected.cloud_task_resources())
            else:
                resources.append(selected)
        references: dict[ResourceRef[Any], None] = {}
        for item in resources:
            selection = inspect.unwrap(item, stop=is_operation)
            if is_operation(selection):
                raise OperatorNotSupported("Cloud tasks cannot use local operations")
            try:
                reference = ref(selection)
            except NotCloudResolvable:
                if any(item is resource for resource in self.resources):
                    raise OperatorNotSupported(
                        "Cloud tasks cannot use non-cloud-native resources"
                    ) from None
                raise
            if reference.kind == "device":
                raise OperatorNotSupported("Pass the device as the cloud task target")
            references[reference] = None
        if references and ref(device).kind != "device":
            raise OperatorNotSupported("Invalid device reference")
        return list(references)

    async def _legacy_credentials(self) -> list[Credential]:
        """Group cloud task credential names by package."""
        references: dict[str, set[str]] = {}
        for extension in self.extensions:
            inputs = await extension.cloud_task_inputs()
            for reference in inputs.credential_references:
                references.setdefault(reference.package, set()).add(reference.name)
        return [
            {"package_name": package, "credential_names": sorted(names)}
            for package, names in references.items()
        ]

    def _warn(self, message: str) -> None:
        logger.warning("%s", message)
        if self._on_task_warning is not None:
            try:
                self._on_task_warning(message)
            except Exception:
                logger.warning("Cloud task warning callback failed")

    async def _stop(self, task_id: str) -> asyncio.CancelledError | None:
        if task_id == "unknown":
            message = "A cloud task may have started; check the Mobilerun dashboard."
            self._warn(message)
            return None

        async def stop_with_timeout() -> None:
            try:
                async with asyncio.timeout(
                    get_settings().MOBILERUN_CLOUD_TASK_STOP_TIMEOUT_SECONDS
                ):
                    result = await self._tasks.stop(task_id)
                    if result.cancelled:
                        return
            except (Exception, asyncio.CancelledError):
                pass
            message = (
                f"Could not confirm cloud task {task_id} stopped; "
                f"run `mobilerun task stop {shlex.quote(task_id)}`."
            )
            self._warn(message)

        # Keep waiting for the bounded stop even if the caller is cancelled again.
        cleanup = asyncio.create_task(stop_with_timeout())
        cancellation = None
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as exc:
                cancellation = exc
        return cancellation
