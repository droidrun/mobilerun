"""Importing or asking for CLI information must not initialize backends."""

import subprocess
import sys

from click.testing import CliRunner

from mobilerun.cli.app import cli


def test_library_and_cli_information_are_lazy():
    script = """
import sys
import logging
import mobilerun
import mobilerun.models
import mobilerun.core

def assert_not_loaded(*prefixes):
    loaded = [name for name in sys.modules
              if any(name == p or name.startswith(p + '.') for p in prefixes)]
    assert not loaded, loaded

assert not logging.getLogger('mobilerun').handlers
assert_not_loaded('mobilerun_sdk', 'adbutils', 'async_adbutils', 'httpx', 'PIL',
                  'mobilerun_core_local', 'mobilerun.clients.cloud.transport.client',
                  'mobilerun.agents', 'mobilerun_agents')

from click.testing import CliRunner
from mobilerun.addons.plugins import discover
from mobilerun.addons.settings import CLI_ENTRY_POINT_GROUP
from mobilerun.cli.app import cli

runner = CliRunner()
result = runner.invoke(cli, ['--help'])
assert result.exit_code == 0, (result.output, result.exception)
names = {'account', 'device', 'doctor', 'skills'}
if 'agent' in discover(CLI_ENTRY_POINT_GROUP):
    names.add('agent')
rows = [line.split(maxsplit=1) for line in result.output.splitlines()
        if line.startswith('  ') and line.strip() and line.split()[0] in names | {'agent'}]
assert {row[0] for row in rows} == names, rows
assert all(len(row) == 2 and row[1] for row in rows), rows
assert_not_loaded('InquirerPy', 'prompt_toolkit', 'mobilerun.agents', 'mobilerun_agents')

result = runner.invoke(cli, ['--version'])
assert result.exit_code == 0, (result.output, result.exception)
assert_not_loaded('InquirerPy', 'prompt_toolkit', 'mobilerun.agents', 'mobilerun_agents')
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_unknown_alias_suggests_current_command():
    result = CliRunner().invoke(cli, ["devices"])
    assert "Did you mean 'device'?" in result.output
