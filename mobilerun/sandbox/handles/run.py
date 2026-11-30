"""Synchronous handle to a sandbox execution."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from .. import execution as _execution
from ..errors import SandboxRunError
from ..helpers.sync import run_sync
from ..helpers.validation import validate_typed
from ..models import JSON
from ..settings import get_sandbox_settings

if TYPE_CHECKING:
    from .remote import Remote


class Run:
    """A run keyed by invocation or execution ID."""

    def __init__(
        self,
        remote: Remote,
        *,
        invocation_id: str | None = None,
        execution_id: str | None = None,
        snapshot: JSON | None = None,
    ) -> None:
        self.remote = remote
        self._snapshot = deepcopy(snapshot) if snapshot is not None else {}
        self.invocation_id = invocation_id or self._snapshot.get("invocationId")
        self._id = execution_id or self._snapshot.get("id")
        self._billing = remote._billing

    @property
    def id(self) -> str:
        if self._id is None:
            if self.invocation_id is None:
                raise SandboxRunError("Provide an invocation or execution ID")
            self._id = run_sync(
                partial(
                    _execution.resolve_execution,
                    self.remote.name,
                    self.invocation_id,
                    deadline=time.monotonic()
                    + get_sandbox_settings().MOBILERUN_SANDBOX_RUN_TIMEOUT,
                    billing=self._billing,
                )
            )
        return self._id

    @property
    def status(self) -> str:
        self._snapshot = run_sync(
            partial(_execution.execution_snapshot, self.id, billing=self._billing)
        )
        return self._snapshot["status"]

    @property
    def started_at(self) -> str | None:
        return self._snapshot.get("startedAt")

    @property
    def ended_at(self) -> str | None:
        return self._snapshot.get("finishedAt")

    @property
    def duration(self) -> float | None:
        start, end = self.started_at, self.ended_at
        if not start or not end:
            return None
        return (
            datetime.fromisoformat(end) - datetime.fromisoformat(start)
        ).total_seconds()

    @property
    def snapshot(self) -> JSON:
        return deepcopy(self._snapshot)

    def result(self, timeout: float | None = None) -> Any:
        """Wait for completion and validate the function result when typed."""
        if timeout is None:
            timeout = get_sandbox_settings().MOBILERUN_SANDBOX_RUN_TIMEOUT
        self._snapshot = run_sync(
            partial(
                _execution.wait_result,
                self.remote.name,
                invocation_id=self.invocation_id,
                execution_id=self._id,
                timeout=timeout,
                billing=self._billing,
            )
        )
        self._id = self._snapshot["id"]
        # The orchestration helper validates the execution and function steps.
        step = next(
            step
            for step in self._snapshot["result"]["steps"]
            if isinstance(step, dict) and step.get("uses") == "functions.run"
        )
        value = step["body"]["result"]
        output_type = self.remote.output_type
        return (
            validate_typed(
                TypeAdapter(output_type).validate_json, json.dumps(value), output_type
            )
            if output_type is not None
            else deepcopy(value)
        )

    def logs(self) -> str:
        """Return execution logs through the cloud boundary."""
        return run_sync(
            partial(_execution.execution_logs, self.id, billing=self._billing)
        )
