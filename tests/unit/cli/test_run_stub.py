"""The retired command only shows a migration hint unless a plugin owns it."""

import sys
from importlib.metadata import EntryPoint
from types import ModuleType

import click
import pytest
from click.testing import CliRunner

from mobilerun.addons import plugins
from mobilerun.cli.app import cli


@pytest.fixture
def cli_entries(monkeypatch):
    entries = []
    monkeypatch.setattr(
        plugins.metadata,
        "entry_points",
        lambda *, group: entries if group == "mobilerun.cli" else [],
    )
    return entries


def test_retired_run_shows_migration_hint_on_stderr(cli_entries):
    result = CliRunner().invoke(cli, ["run"])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "moved to `mobilerun agent run`" in result.stderr
    assert "mobilerun-agents add-on" in result.stderr
    assert "pip install" not in result.stderr


def test_retired_run_ignores_arguments_and_options(cli_entries):
    runner = CliRunner()
    expected = runner.invoke(cli, ["run"])
    result = runner.invoke(
        cli,
        ["run", "private prompt", "--token=private-token", "--help", "-h", "--", "-q"],
    )

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "mobilerun agent run" in result.stderr
    assert result.stderr == expected.stderr


def test_retired_run_is_hidden_from_help(cli_entries):
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "run" not in [
        line.split()[0] for line in result.stdout.splitlines() if line.strip()
    ]


def test_run_plugin_takes_precedence(cli_entries, monkeypatch):
    @click.command("run")
    @click.option("--mode", required=True)
    def plugin_run(mode):
        click.echo(f"plugin run: {mode}")

    module = ModuleType("example_plugin.cli")
    module.PLUGIN_API_VERSION = 1
    module.run = plugin_run
    monkeypatch.setitem(sys.modules, module.__name__, module)
    entry = EntryPoint("run", "example_plugin.cli:run", "mobilerun.cli")
    cli_entries.append(entry)

    result = CliRunner().invoke(cli, ["run", "--mode", "plugin-specific"])

    assert result.exit_code == 0
    assert result.stdout == "plugin run: plugin-specific\n"
    assert result.stderr == ""
