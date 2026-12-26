"""Framework agent runs with installed entry points and a fake connection."""

import sys
from contextlib import asynccontextmanager
from importlib.metadata import EntryPoint
from types import ModuleType
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner

from mobilerun.addons import plugins
from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import device
from mobilerun.core.operator import Operator
from mobilerun.core.runs import recording_policy
from mobilerun.models.results import ExecutionResult


@pytest.fixture
def plugin(monkeypatch):
    module = ModuleType("sample_operator")
    module.PLUGIN_API_VERSION = 1
    module.connect = AsyncMock()
    module.result = ExecutionResult(
        success=True, answer="Done", device="fake", steps=2, trajectory_path="run.jsonl"
    )
    module.events = []

    class Sample(Operator):
        async def do(self, device, instruction, *, max_steps):
            module.events.append(
                (instruction, max_steps, self.selection, recording_policy()[0])
            )
            return module.result

    module.Sample = Sample
    module.entries = {
        "mobilerun.operators": [
            EntryPoint("sample", "sample_operator:Sample", "mobilerun.operators")
        ]
    }
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        plugins, "installed_entries", lambda group: module.entries.get(group, [])
    )
    monkeypatch.setattr(device, "connect_device", module.connect)
    return module


@pytest.fixture
def adapter(plugin):
    class Adapter:
        options = [click.Option(["--tone"], type=click.Choice(["brief", "long"]))]

        @asynccontextmanager
        async def open(self, **values):
            plugin.events.append(values)
            try:
                yield plugin.Sample()
            finally:
                plugin.events.append("closed")

    plugin.adapter = Adapter()
    plugin.entries["mobilerun.operator_cli"] = [
        EntryPoint("sample", "sample_operator:adapter", "mobilerun.operator_cli")
    ]
    return plugin


def invoke(*args):
    return CliRunner().invoke(
        cli, ["agent", "run", "task", "--android", "-d", "fake", *args]
    )


def test_run_installed_operator(plugin):
    result = invoke("--operator", "sample", "--steps", "4", "--no-record")
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert "Done" in result.stdout
    assert "Steps: 2" in result.stdout
    assert "Recording: run.jsonl" in result.stdout
    assert plugin.events == [("task", 4, (), False)]


def test_failure_reason(plugin):
    plugin.result.success = False
    plugin.result.answer = "No matching item"
    result = invoke("--operator=sample")
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "No matching item" in result.stderr
    assert "Steps: 2" in result.stderr
    assert "Recording: run.jsonl" in result.stderr


def test_empty_answer(plugin):
    plugin.result.answer = None
    result = invoke("--operator", "sample")
    assert "Task completed." in result.stdout


def test_missing_default_before_connection(plugin):
    result = invoke()
    assert result.exit_code == 1
    assert "Available operators: sample" in result.stderr
    assert "Install" in result.stderr
    plugin.connect.assert_not_awaited()


def test_option_help_is_local(adapter):
    assert "--tone" in invoke("--operator=sample", "--help").stdout
    assert "--tone" not in invoke("--help").stdout
    assert "No such option: --tone" in invoke("--tone", "brief").stderr


def test_plugin_options_and_lifetime(adapter):
    result = invoke("--tone", "brief", "--operator", "sample")
    assert result.exit_code == 0, result.output
    assert adapter.events == [{"tone": "brief"}, ("task", None, None, True), "closed"]


def test_interrupt_closes_adapter(adapter):
    adapter.Sample.do = AsyncMock(side_effect=KeyboardInterrupt)
    result = invoke("--operator", "sample")
    assert result.exit_code == 130
    assert adapter.events == [{"tone": None}, "closed"]
    adapter.connect.return_value.aclose.assert_awaited_once()


@pytest.mark.parametrize(
    "flags", [["--steps"], ["-d"], ["--other", "goal"], ["--help"]]
)
def test_generic_collision(adapter, flags):
    adapter.adapter.options = [click.Option(flags)]
    result = invoke("--operator", "sample", "--help")
    assert result.exit_code == 1
    assert "sample" in result.stderr
    assert "conflict" in result.stderr


def test_adapter_api_version(adapter):
    adapter.PLUGIN_API_VERSION = 2
    result = invoke("--operator", "sample", "--help")
    assert result.exit_code == 1
    assert "PLUGIN_API_VERSION" in result.stderr


def test_build_error(adapter):
    adapter.adapter.open = lambda **values: int("invalid")
    result = invoke("--operator", "sample")
    assert result.exit_code == 1
    assert "invalid literal" in result.stderr
    assert len(result.stderr.splitlines()) == 1
