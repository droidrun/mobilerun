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
from mobilerun.core.operator import CloudAgentOperator, Operator
from mobilerun.core.runs import recording_policy
from mobilerun.models.results import ExecutionResult


@pytest.fixture
def operator_base():
    return Operator


@pytest.fixture
def plugin(monkeypatch, operator_base):
    module = ModuleType("sample_operator")
    module.PLUGIN_API_VERSION = 1
    module.connect = AsyncMock()
    module.result = ExecutionResult(
        success=True, answer="Done", device="fake", steps=2, trajectory_path="run.jsonl"
    )
    module.events = []

    class Sample(operator_base):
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


@pytest.mark.parametrize(
    "operator_base,selection", [(Operator, ()), (CloudAgentOperator, None)]
)
def test_run_installed_operator(plugin, selection):
    result = invoke("--operator", "sample", "--steps", "4", "--no-record")
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert "Done" in result.stdout
    assert "Steps: 2" in result.stdout
    assert "Recording: run.jsonl" in result.stdout
    assert plugin.events == [("task", 4, selection, False)]


def test_failure_reason(plugin):
    plugin.result.success = False
    plugin.result.answer = "No matching item"
    result = invoke("--operator=sample")
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "No matching item" in result.stderr
    assert "Steps: 2" in result.stderr
    assert "Recording: run.jsonl" in result.stderr


@pytest.mark.parametrize(
    "success,code,stream,message",
    [(True, 0, "stdout", "Task completed."), (False, 1, "stderr", "Task failed.")],
)
def test_empty_answer(plugin, success, code, stream, message):
    plugin.result.success = success
    plugin.result.answer = None
    result = invoke("--operator", "sample")
    assert result.exit_code == code
    assert getattr(result, stream).splitlines()[0] == message


def test_missing_default_before_connection(plugin):
    result = invoke()
    assert result.exit_code == 1
    assert "Available operators: sample" in result.stderr
    assert "Install" in result.stderr
    plugin.connect.assert_not_awaited()


def test_option_help_is_local(adapter):
    assert "--tone" in invoke("--operator=sample", "--help").stdout
    assert "--tone" not in invoke("--help").stdout


def test_unselected_operator_option(adapter):
    result = invoke("--tone", "brief")
    assert result.exit_code == 2
    assert "No such option: --tone" in result.stderr
    adapter.connect.assert_not_awaited()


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


def test_constructor_error(plugin):
    class Broken(plugin.Sample):
        def __init__(self, *, tools):
            raise TypeError("bad constructor")

    plugin.Sample = Broken
    result = invoke("--operator", "sample")
    assert result.exit_code == 1
    assert result.stderr == "Error: Operator 'sample': bad constructor\n"


def test_build_error(adapter):
    adapter.adapter.open = lambda **values: int("invalid")
    result = invoke("--operator", "sample")
    assert result.exit_code == 1
    assert "invalid literal" in result.stderr
    assert len(result.stderr.splitlines()) == 1


@pytest.mark.parametrize("option", ["--operator", "--steps"])
def test_complete_missing_value(plugin, option):
    result = CliRunner().invoke(
        cli,
        [],
        prog_name="mobilerun",
        env={
            "_MOBILERUN_COMPLETE": "bash_complete",
            "COMP_WORDS": f"mobilerun agent run {option} ",
            "COMP_CWORD": "4",
        },
    )
    assert result.exit_code == 0
    assert not result.output.strip()


def test_close_failure_keeps_result(adapter):
    @asynccontextmanager
    async def broken_close(**values):
        yield adapter.Sample()
        raise OSError("closed")

    adapter.adapter.open = broken_close
    result = invoke("--operator", "sample")
    assert result.exit_code == 1
    assert result.stdout == "Done\nSteps: 2\nRecording: run.jsonl\n"
    assert result.stderr


def test_suppressed_exception(adapter):
    @asynccontextmanager
    async def suppress(**values):
        try:
            yield adapter.Sample()
        except RuntimeError:
            pass

    adapter.Sample.do = AsyncMock(side_effect=RuntimeError)
    adapter.adapter.open = suppress
    result = invoke("--operator", "sample")
    assert result.exit_code == 1
    assert "Operator 'sample' ended without a result" in result.stderr


def test_duplicate_adapter(adapter, monkeypatch):
    entries = adapter.entries["mobilerun.operator_cli"]
    entries.append(EntryPoint("sample", "other:adapter", "mobilerun.operator_cli"))
    monkeypatch.setattr(plugins, "distribution_name", lambda entry: entry.module)
    result = invoke("--operator", "sample")
    adapter.connect.assert_not_awaited()
    assert result.exit_code == 1
    assert "sample_operator" in result.stderr
    assert "other" in result.stderr


def test_verbatim_output(plugin):
    plugin.result.answer = "Result is 5:100:3"
    plugin.result.trajectory_path = "a" * 90 + ".jsonl"
    result = invoke("--operator", "sample")
    assert (
        result.stdout
        == "Result is 5:100:3\nSteps: 2\nRecording: " + "a" * 90 + ".jsonl\n"
    )


def test_validation_error_hides_input(adapter):
    from pydantic import TypeAdapter

    adapter.adapter.open = lambda **values: TypeAdapter(int).validate_python(
        "private-input"
    )
    result = invoke("--operator", "sample")
    assert result.exit_code == 1
    assert "private-input" not in result.output
    assert "validation" in result.stderr.lower()


def test_empty_build_error(adapter):
    def fail(**values):
        raise ValueError()

    adapter.adapter.open = fail
    result = invoke("--operator", "sample")
    assert "could not be built (ValueError)" in result.stderr


def test_invalid_operator(adapter):
    @asynccontextmanager
    async def invalid(**values):
        yield None

    adapter.adapter.open = invalid
    result = invoke("--operator", "sample")
    assert result.exit_code == 1
    assert "open() must yield an Operator" in result.stderr


def test_broken_operator_has_no_install_hint(plugin):
    del plugin.Sample
    result = invoke("--operator", "sample")
    assert "failed to load" in result.stderr
    assert "Install" not in result.stderr
    plugin.connect.assert_not_awaited()


def test_setup_group_help(plugin):
    plugin.setup = click.Group(commands={"customize": click.Command("customize")})
    plugin.entries["mobilerun.cli"] = [
        EntryPoint("agent", "sample_operator:setup", "mobilerun.cli")
    ]
    result = CliRunner().invoke(cli, ["agent", "--help"])
    assert "customize" in result.stdout
    assert "run" in result.stdout


def test_unknown_agent_command(plugin):
    result = CliRunner().invoke(cli, ["agent", "rnu"])
    assert result.exit_code == 2
    assert "No such command" in result.stderr
    assert "Did you mean 'run'?" in result.stderr
