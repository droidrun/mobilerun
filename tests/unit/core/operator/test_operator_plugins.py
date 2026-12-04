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
    entry = Mock(spec=metadata.EntryPoint, name="entry")
    entry.name = "inventory"
    entry.value = "example:Inventory"
    entry.dist = SimpleNamespace(metadata={"Name": "example-operators"})
    module = ModuleType("example")
    module.PLUGIN_API_VERSION = 1
    entry.module = module.__name__
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *, group: [entry] if group == "mobilerun.operators" else [],
    )
    return entry


def test_incompatible_operator_propagates_plugin_api_error(entry):
    from mobilerun.core.operator import load_operator

    sys.modules[entry.module].PLUGIN_API_VERSION = 2
    entry.load.return_value = type("Inventory", (Operator,), {})

    with pytest.raises(
        PluginAPIVersionError,
        match="inventory.*example-operators.*declared 2.*version: 1",
    ):
        load_operator("inventory")


def test_unknown_operator_lists_available_names_without_importing(entry):
    from mobilerun.core.operator import load_operator
    from mobilerun.errors.operator_plugins import OperatorPluginError

    with pytest.raises(OperatorPluginError, match="missing.*Available.*inventory"):
        load_operator("missing")
    entry.load.assert_not_called()


@pytest.mark.parametrize("export", [object, Operator(), LegacyOperator])
def test_invalid_operator_export_names_distribution(entry, export):
    from mobilerun.core.operator import load_operator
    from mobilerun.errors.operator_plugins import OperatorPluginError

    entry.load.return_value = export
    with pytest.raises(OperatorPluginError, match="inventory.*example-operators"):
        load_operator("inventory")


def test_broken_operator_preserves_import_error(entry):
    from mobilerun.core.operator import load_operator
    from mobilerun.errors.operator_plugins import OperatorPluginError

    failure = ImportError("private import details")
    entry.load.side_effect = failure
    with pytest.raises(
        OperatorPluginError, match="inventory.*example-operators"
    ) as exc:
        load_operator("inventory")
    assert exc.value.__cause__ is failure
    assert "private import details" not in str(exc.value)
