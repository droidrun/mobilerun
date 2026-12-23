"""Validate class entry points before constructing an operator."""

import sys
from importlib import metadata
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from mobilerun.core.extensions import Extension
from mobilerun.core.operator import Operator, create_operator, load_operator
from mobilerun.errors import PluginAPIVersionError
from mobilerun.errors.operator_plugins import OperatorPluginError


class LegacyOperator(Operator):
    def __init__(self):
        pass


class ToolsOperator(Operator):
    def __init__(self, *, tools=None):
        super().__init__(tools=tools)


class ExtensionsOperator(Operator):
    def __init__(self, *, extensions=()):
        super().__init__(extensions=extensions)


class OptionsOperator(Operator):
    def __init__(self, **options):
        self.options = options
        super().__init__()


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


def test_operator_plugin_requires_a_selection_keyword(entry):
    entry[1].return_value = LegacyOperator
    with pytest.raises(
        OperatorPluginError,
        match="must be constructible with tools= or extensions= alone",
    ):
        load_operator("inventory")


@pytest.mark.parametrize("operator", [ToolsOperator, ExtensionsOperator])
def test_load_operator_accepts_either_selection_keyword(entry, operator):
    entry[1].return_value = operator
    assert load_operator("inventory") is operator


def test_create_operator_passes_tools_when_named():
    operator = create_operator(ToolsOperator, [])
    assert operator.selection == ()


def test_create_operator_passes_extensions_to_options_constructor():
    item = object()
    operator = create_operator(OptionsOperator, [item], start_from_step=3)
    assert operator.options == {"extensions": [item], "start_from_step": 3}


def test_plugin_with_required_extensions_and_optional_tools_keeps_selection(entry):
    class Plugin(Operator):
        def __init__(self, *, extensions, tools=()):
            super().__init__(tools=extensions)

    entry[1].return_value = Plugin
    item = Extension(name="inventory")
    operator = create_operator(load_operator("inventory"), [item])
    assert operator.selection == (item,)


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
async def test_local_tasks_run_legacy_operator_with_only_selected_grants(entry):
    from mobilerun_core.testing import FakeDevice
    from pydantic import BaseModel

    from mobilerun import Tasks
    from mobilerun.models.results import ExecutionResult

    class Inventory(BaseModel):
        count: int

    calls = []

    class InventoryOperator(ExtensionsOperator):
        async def _execute(self, device, instruction, *, output, max_steps, timeout):
            actions = self.bound_actions(device, native_names=None, wait_duration=0)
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
        with pytest.warns(
            DeprecationWarning, match="extensions= is deprecated"
        ) as caught:
            operator = create_operator(load_operator("inventory"), [phone.tap])
        assert len(caught) == 1
        tasks = Tasks(device=phone, agent=operator)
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
