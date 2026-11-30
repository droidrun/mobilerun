"""Lazy synchronous handle to a named cloud function."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

from pydantic import BaseModel

from mobilerun.models.billing import Billing
from mobilerun.utils.billing.retry import with_billing_retry

from .. import execution as _execution
from .. import flows as _flows
from ..billing import resolve_billing
from ..errors import SandboxDeploymentError
from ..helpers.sync import run_sync
from ..helpers.validation import validate_typed, validation_payload
from ..models import JSON, Endpoint
from .run import Run


class Remote:
    """A named function handle; lookup itself does not contact the cloud."""

    def __init__(
        self,
        name: str,
        input_type: type[BaseModel] | None = None,
        output_type: type[BaseModel] | None = None,
        *,
        billing: Billing | str | None = None,
    ) -> None:
        self.name = name
        self.input_type = input_type
        self.output_type = output_type
        self._billing = resolve_billing(billing)

    def _mode(self, billing: Billing | str | None) -> Billing:
        return self._billing if billing is None else resolve_billing(billing)

    @property
    def _description(self) -> JSON:
        return run_sync(
            partial(_flows.describe_remote, self.name, billing=self._billing)
        )

    @property
    def function_id(self) -> str:
        return self._description["function_id"]

    @property
    def version(self) -> int:
        return self._description["version"]

    @property
    def flow_id(self) -> str:
        flow_id = self._description.get("flow_id")
        if flow_id is None:
            raise SandboxDeploymentError(
                "Sandbox flow not found", missing_deployment=True
            )
        return flow_id

    @property
    def endpoint(self) -> Endpoint:
        endpoint = self._description.get("endpoint")
        if endpoint is None:
            raise SandboxDeploymentError(
                "Sandbox endpoint not found", missing_deployment=True
            )
        return Endpoint(**endpoint)

    def fire(
        self,
        input: Mapping[str, Any] | BaseModel | None = None,
        *,
        billing: Billing | str | None = None,
        **values: Any,
    ) -> Run:
        """Enqueue a run without waiting for execution to start."""
        if input is not None and values:
            raise TypeError("Pass either input= or keyword payload values, not both")
        if input is None:
            data: Mapping[str, Any] | BaseModel = values
        elif not isinstance(input, (BaseModel, Mapping)):
            raise TypeError("input must be a mapping or a pydantic BaseModel")
        else:
            data = input
        if self.input_type is not None and not isinstance(data, self.input_type):
            if isinstance(data, BaseModel):
                data = validation_payload(data)
            data = validate_typed(self.input_type.model_validate, data, self.input_type)
        payload = (
            validation_payload(data) if isinstance(data, BaseModel) else dict(data)
        )
        fired, mode = run_sync(
            partial(
                with_billing_retry,
                lambda attempt: _execution.fire_remote(
                    self.name, payload, billing=attempt
                ),
                self._mode(billing),
            )
        )
        run = Run(self, invocation_id=fired["invocation_id"])
        run._billing = mode
        return run

    def __call__(
        self,
        input: Mapping[str, Any] | BaseModel | None = None,
        *,
        billing: Billing | str | None = None,
        **values: Any,
    ) -> Any:
        return self.fire(input=input, billing=billing, **values).result()

    def runs(
        self, limit: int = 10, *, billing: Billing | str | None = None
    ) -> list[Run]:
        """Read recent executions, newest first."""
        if limit <= 0:
            return []
        mode = self._mode(billing)
        rows = run_sync(partial(_execution.recent_runs, self.name, limit, billing=mode))
        runs = []
        for row in rows:
            run = Run(self, execution_id=row["id"], snapshot=row)
            run._billing = mode
            runs.append(run)
        return runs

    def enable(
        self, *, billing: Billing | str | None = None, yes: bool = False
    ) -> JSON:
        """Enable this owned flow."""
        result, _ = run_sync(
            partial(
                with_billing_retry,
                lambda attempt: _flows.set_enabled(self.name, True, billing=attempt),
                self._mode(billing),
                yes=yes,
            )
        )
        return result

    def disable(self, *, billing: Billing | str | None = None) -> JSON:
        """Pause this owned flow until enabled again."""
        return run_sync(
            partial(_flows.set_enabled, self.name, False, billing=self._mode(billing))
        )
