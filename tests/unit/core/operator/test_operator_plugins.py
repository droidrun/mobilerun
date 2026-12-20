"""Validate class entry points before constructing an operator."""

import sys
from importlib import metadata
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from mobilerun.core.operator import Operator
from mobilerun.errors import PluginAPIVersionError


class LegacyOperator(Operator):
    def __init__(self):
        pass


@pytest.fixture
def entry(monkeypatch):
    entry = metadata.EntryPoint(
        "inventory", "example:Inventory", "mobilerun.operators"
    )._for(SimpleNamespace(metadata={"Name": "example-operators"}))
    module = ModuleType("example")
    module.PLUGIN_API_VERSION = 1
    export = Mock()

    def resolve(name):
        if name != "Inventory":
            raise AttributeError(name)
        return export()

    module.__getattr__ = resolve
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *, group: [entry] if group == "mobilerun.operators" else [],
    )
    return module, export


def test_incompatible_operator_propagates_plugin_api_error(entry):
    from mobilerun.core.operator import load_operator

    module, export = entry
    module.PLUGIN_API_VERSION = 2

    with pytest.raises(
        PluginAPIVersionError,
        match="inventory.*example-operators.*declared 2.*version: 1",
    ):
        load_operator("inventory")
    export.assert_not_called()


def test_unknown_operator_lists_available_names_without_importing(entry):
    from mobilerun.core.operator import load_operator
    from mobilerun.errors.operator_plugins import OperatorPluginError

    with pytest.raises(OperatorPluginError, match="missing.*Available.*inventory"):
        load_operator("missing")
    entry[1].assert_not_called()


@pytest.mark.parametrize("export", [object, Operator(), LegacyOperator])
def test_invalid_operator_export_names_distribution(entry, export):
    from mobilerun.core.operator import load_operator
    from mobilerun.errors.operator_plugins import OperatorPluginError

    entry[1].return_value = export
    with pytest.raises(OperatorPluginError, match="inventory.*example-operators"):
        load_operator("inventory")


def test_broken_operator_preserves_import_error(entry):
    from mobilerun.core.operator import load_operator
    from mobilerun.errors.operator_plugins import OperatorPluginError

    failure = ImportError("private import details")
    entry[1].side_effect = failure
    with pytest.raises(
        OperatorPluginError, match="inventory.*example-operators"
    ) as exc:
        load_operator("inventory")
    assert exc.value.__cause__ is failure
    assert "private import details" not in str(exc.value)


@pytest.mark.anyio
async def test_local_tasks_run_loaded_operator_with_only_selected_grants(entry):
    from mobilerun_core.testing import FakeDevice
    from pydantic import BaseModel

    from mobilerun import Tasks
    from mobilerun.core.operator import load_operator
    from mobilerun.models.results import ExecutionResult

    class Inventory(BaseModel):
        count: int

    calls = []

    class InventoryOperator(Operator):
        async def _execute(self, device, instruction, *, output, max_steps, timeout):
            actions = self.bound_actions(
                device, native_names=None, tools_supplied=False, wait_duration=0
            )
            calls.append(
                (
                    device,
                    instruction,
                    output,
                    max_steps,
                    timeout,
                    [a.name for a in actions],
                )
            )
            return ExecutionResult(
                device=device.id,
                success=True,
                answer="two",
                steps=1,
                output=output(count=2),
            )

    entry[1].return_value = InventoryOperator
    async with FakeDevice.build() as phone:
        operator = load_operator("inventory")(extensions=[phone.tap])
        tasks = Tasks(device=phone, operator=operator)
        started = await tasks.run(
            device_id=phone.id,
            task="count",
            output_schema=Inventory,
            max_steps=3,
            execution_timeout=10,
        )
        status = await started.wait()
        assert status.terminal and status.succeeded and status.status == "completed"
        assert (status.message, status.steps, status.output) == ("two", 1, {"count": 2})
        assert await started.wait() == status
        assert not (await started.stop()).cancelled
        assert calls == [(phone, "count", Inventory, 3, 10, ["tap"])]
        await phone.tap(1, 2)
