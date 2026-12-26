"""A local operator execution with the SDK's wait and stop semantics."""

import asyncio
import logging
from math import inf
from uuid import uuid4

from mobilerun_core import Device
from mobilerun_core.domains import Task
from mobilerun_core.domains.cloud import (
    TaskStatus,
    TaskStop,
    WaitFailureError,
    WaitTimeoutError,
)
from pydantic import BaseModel

from mobilerun.errors import MobilerunError

from .base import Operator

logger = logging.getLogger(__name__)
_running_tasks: set[asyncio.Task[TaskStatus]] = set()


def _wait_failure(status: TaskStatus) -> WaitFailureError:
    error = WaitFailureError(status)
    if status.status == "cancelled":
        error.args = ("Local task was cancelled",)
    else:
        error.args = (f"Local task failed: {status.message or status.failure_code}",)
    return error


class LocalTask(Task):
    """One execution shared by all waiters."""

    def __init__(
        self,
        operator: Operator,
        device: Device,
        task: str,
        output: type[BaseModel] | None,
        max_steps: int | None,
        timeout: float | None,
    ) -> None:
        self._id = str(uuid4())

        async def execute() -> TaskStatus:
            self._deadline = asyncio.timeout(timeout)
            async with self._deadline:
                result = await operator.do(
                    device, task, output=output, max_steps=max_steps, timeout=timeout
                )
            return TaskStatus(
                status="completed" if result.success else "failed",
                terminal=True,
                succeeded=result.success,
                failureCode=None if result.success else "agent_failed",
                message=result.answer,
                steps=result.steps,
                output=(
                    result.output.model_dump(mode="json")
                    if result.output is not None
                    else None
                ),
            )

        def observe(run: asyncio.Task[TaskStatus]) -> None:
            _running_tasks.discard(run)
            if not run.cancelled() and (error := run.exception()) is not None:
                logger.debug("Local task %s failed: %s", self.id, type(error).__name__)

        self._run = asyncio.create_task(execute())
        _running_tasks.add(self._run)
        self._run.add_done_callback(observe)

    @property
    def id(self) -> str:
        return self._id

    async def wait(
        self, *, timeout: float = 600, poll_interval: float = 1
    ) -> TaskStatus:
        """Wait without polling or propagating waiter cancellation to the operator."""
        if not (0 < timeout < inf and 0 < poll_interval < inf):
            raise ValueError("timeout and poll_interval must be positive")
        if not self._run.done():
            _, pending = await asyncio.wait({self._run}, timeout=timeout)
            if pending:
                raise WaitTimeoutError("Timed out waiting for local task")
        if self._run.cancelled():
            raise _wait_failure(
                TaskStatus(status="cancelled", terminal=True, succeeded=False)
            )
        error = self._run.exception()
        if error is not None:
            expired = isinstance(error, TimeoutError) and self._deadline.expired()
            message = str(error) if isinstance(error, MobilerunError) else ""
            raise _wait_failure(
                TaskStatus(
                    status="failed",
                    terminal=True,
                    succeeded=False,
                    failureCode="execution_timeout" if expired else "agent_failed",
                    message=(
                        "Execution deadline expired"
                        if expired
                        else message or type(error).__name__
                    ),
                )
            ) from error
        status = self._run.result()
        if not status.succeeded:
            raise _wait_failure(status)
        return status

    async def stop(self) -> TaskStop:
        """Request cancellation once and wait for operator cleanup."""
        requested = not self._run.cancelling() and self._run.cancel()
        if not self._run.done():
            await asyncio.wait({self._run})
        return TaskStop(cancelled=requested and self._run.cancelled())
