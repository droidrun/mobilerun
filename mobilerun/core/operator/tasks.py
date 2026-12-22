"""Local tasks on a caller-owned device."""

from collections.abc import AsyncIterator

from mobilerun_core import Device
from mobilerun_core.domains import ResourceNotFound, Task
from mobilerun_core.domains import Tasks as CoreTasks
from pydantic import BaseModel

from .base import Operator
from .task import LocalTask


class Tasks(CoreTasks):
    """Run a configured operator and retain its handles for this manager's lifetime."""

    def __init__(self, *, device: Device, operator: Operator) -> None:
        if isinstance(operator, type):
            raise TypeError("operator must be an instance, for example AgentOperator()")
        self._device = device
        self._operator = operator
        self._tasks: dict[str, Task] = {}

    async def run(
        self,
        *,
        task: str,
        device_id: str | None = None,
        output_schema: type[BaseModel] | None = None,
        max_steps: int | None = None,
        execution_timeout: float | None = None,
    ) -> Task:
        """Start one operator call on the bound device. Omit device_id or pass its ID."""
        if device_id is not None and device_id != self._device.id:
            raise ValueError("device_id must match the bound device")
        if output_schema is not None and not (
            isinstance(output_schema, type) and issubclass(output_schema, BaseModel)
        ):
            raise TypeError("output_schema must be a Pydantic model class")
        started = LocalTask(
            self._operator,
            self._device,
            task,
            output_schema,
            max_steps,
            execution_timeout,
        )
        self._tasks[started.id] = started
        return started

    async def get(self, id: str) -> Task:
        """Look up a handle started here."""
        if id not in self._tasks:
            raise ResourceNotFound("task", id)
        return self._tasks[id]

    async def list(self) -> AsyncIterator[Task]:
        """Iterate a snapshot in submission order."""
        for started in tuple(self._tasks.values()):
            yield started
