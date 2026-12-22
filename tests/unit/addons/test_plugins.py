"""Optional plugin discovery, CLI dispatch and base/add-on isolation."""

import json
import sys
import tomllib
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import EntryPoint
from types import ModuleType, SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from mobilerun.addons import plugins
from mobilerun.cli.app import cli
from mobilerun.config.settings import PLUGIN_API_VERSION as SUPPORTED_PLUGIN_API_VERSION
from mobilerun.errors import PluginAPIVersionError
from tests.support.paths import REPO_ROOT

PLUGIN_API_VERSION = 1


def test_plugin_check_help_warns_that_plugin_code_runs():
    result = CliRunner().invoke(cli, ["plugins", "list", "--help"])
    assert result.exit_code == 0
    assert "Imports and runs installed plugin code" in result.output
    assert "trusted plugins only" in " ".join(result.output.split())


def test_plugin_list_only_discovers_supported_groups(monkeypatch):
    groups = []

    def entries(*, group):
        groups.append(group)
        return []

    monkeypatch.setattr(plugins.metadata, "entry_points", entries)
    result = CliRunner().invoke(cli, ["plugins", "list", "--json", "--check"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []
    assert set(groups) == {"mobilerun.cli"}


def test_operator_command_is_only_available_through_cli_entry_point(
    monkeypatch, make_entry
):
    entry = make_entry("operator", click.Command("operator"))
    entry.dist = SimpleNamespace(metadata={"Name": "mobilerun-agents"}, version="1")
    installed = []
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: installed)
    runner = CliRunner()

    result = runner.invoke(cli, ["operator", "--help"])
    assert result.exit_code == 2, result.output
    assert "No such command 'operator'" in result.output

    installed.append(entry)
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0, result.output
    assert "operator" in result.output.split()
    assert entry.loads == 0
    result = runner.invoke(cli, ["operator", "--help"])
    assert result.exit_code == 0, result.output
    assert entry.loads == 1


def test_plain_plugin_list_does_not_import_plugin(monkeypatch, tmp_path):
    marker = tmp_path / "imported"
    (tmp_path / "list_probe.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "PLUGIN_API_VERSION = 1\ncommand = None\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("probe", "list_probe:command", "mobilerun.cli")._for(
        SimpleNamespace(metadata={"Name": "probe"}, version="1")
    )
    monkeypatch.setattr(
        plugins.metadata,
        "entry_points",
        lambda *, group: [entry] if group == "mobilerun.cli" else [],
    )
    result = CliRunner().invoke(cli, ["plugins", "list"])
    assert result.exit_code == 0, result.output
    assert not marker.exists()
    assert "list_probe" not in sys.modules


def test_version_is_checked_after_import(monkeypatch, tmp_path):
    marker = tmp_path / "executed"
    (tmp_path / "runtime_plugin.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "PLUGIN_API_VERSION = int('1')\ncommand = 'works'\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("example", "runtime_plugin:command", "mobilerun.cli")
    try:
        assert plugins.load_entry(entry) == "works"
        assert marker.exists()
    finally:
        sys.modules.pop("runtime_plugin", None)


@dataclass
class Entry:
    name: str
    value: object
    loads: int = 0
    module: str = __name__
    attr: str = "export"


@pytest.fixture
def make_entry(monkeypatch):
    def make(name, value):
        entry = Entry(name, value)
        entry.module = f"_fake_plugin_{id(entry)}"
        module = ModuleType(entry.module)
        module.PLUGIN_API_VERSION = 1

        def resolve(attr):
            if attr != entry.attr:
                raise AttributeError(attr)
            entry.loads += 1
            if isinstance(value, Exception):
                raise value
            return value

        module.__getattr__ = resolve
        monkeypatch.setitem(sys.modules, entry.module, module)
        return entry

    return make


@pytest.mark.parametrize(
    "declaration,reported", [(None, "missing"), (2, "2"), (True, "not an integer")]
)
@pytest.mark.parametrize("distribution", ["demo-plugin", "mobilerun"])
def test_load_rejects_missing_or_incompatible_plugin_api(
    monkeypatch, declaration, reported, distribution
):
    module = ModuleType("example_plugin")
    module.command = click.Command("example")
    # A compatible attribute on the export must not override its module.
    module.command.PLUGIN_API_VERSION = 1
    if declaration is not None:
        module.PLUGIN_API_VERSION = declaration
    monkeypatch.setitem(sys.modules, module.__name__, module)
    entry = EntryPoint("example", "example_plugin:command", "mobilerun.cli")._for(
        SimpleNamespace(metadata={"Name": distribution})
    )
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [entry])
    with pytest.raises(PluginAPIVersionError) as caught:
        plugins.load("mobilerun.cli", "example")
    assert "example" in str(caught.value)
    assert f"declared {reported}" in str(caught.value)
    assert "supported version: 1" in str(caught.value)
    assert not isinstance(caught.value, click.ClickException)
    result = CliRunner().invoke(cli, ["example"])
    assert result.exit_code == 1
    assert f"declared {reported}; supported version: 1" in result.stderr


@pytest.mark.parametrize(
    "declared,error_type,message",
    [
        (2, PluginAPIVersionError, "declared 2; supported version: 1"),
        (1, click.ClickException, "failed to load"),
    ],
)
def test_load_checks_version_before_resolving_missing_export(
    monkeypatch, declared, error_type, message
):
    module = ModuleType("example_plugin")
    module.PLUGIN_API_VERSION = declared
    monkeypatch.setitem(sys.modules, module.__name__, module)
    entry = EntryPoint("example", "example_plugin:removed_command", "mobilerun.cli")
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [entry])

    with pytest.raises(error_type, match=message) as caught:
        plugins.load("mobilerun.cli", "example")
    assert type(caught.value) is error_type


def test_runtime_version_must_match_static_declaration(monkeypatch, tmp_path):
    name = "mutating_plugin"
    (tmp_path / f"{name}.py").write_text(
        "PLUGIN_API_VERSION = 1\nglobals()['PLUGIN_API_VERSION'] = True\ncommand = 'invalid'\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(PluginAPIVersionError, match="not an integer"):
            plugins.load_entry(
                EntryPoint("example", f"{name}:command", "mobilerun.cli")
            )
    finally:
        sys.modules.pop(name, None)


def test_entry_resolves_dotted_attribute_without_loading_again(monkeypatch):
    class NoReloadEntry(EntryPoint):
        def load(self):
            pytest.fail("EntryPoint.load() would look up the module again")

    module = ModuleType("dotted_export_plugin")
    module.PLUGIN_API_VERSION = 1
    module.Command = SimpleNamespace(method=object())
    monkeypatch.setitem(sys.modules, module.__name__, module)
    entry = NoReloadEntry(
        "example", f"{module.__name__}:Command.method", "mobilerun.cli"
    )
    assert plugins.load_entry(entry) is module.Command.method


def test_help_discovers_plugins_without_loading(monkeypatch, make_entry):

    @click.command()
    def extra():
        click.echo("loaded")

    entry = make_entry("extra", extra)
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [entry])
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "extra" in result.output
    assert entry.loads == 0
    assert CliRunner().invoke(cli, ["extra"]).output.strip() == "loaded"
    assert entry.loads == 1


def test_missing_and_broken_plugins(monkeypatch, make_entry):

    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [])
    assert "  agent " not in CliRunner().invoke(cli, ["--help"]).output
    broken = make_entry("agent", ValueError("secret-value"))
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [broken])
    result = CliRunner().invoke(cli, ["agent"])
    assert result.exit_code != 0
    assert "secret-value" not in result.output
    assert "plugin" in result.output.lower()


@pytest.mark.parametrize("error", ["SystemExit", "KeyboardInterrupt"])
def test_plugin_import_exit_is_reported_but_interrupt_propagates(
    monkeypatch, tmp_path, error
):
    (tmp_path / "exiting_plugin.py").write_text(f"raise {error}('private-canary')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("exiting", "exiting_plugin:command", "mobilerun.cli")
    monkeypatch.setattr(
        plugins.metadata,
        "entry_points",
        lambda *, group: [entry] if group == "mobilerun.cli" else [],
    )
    if error == "KeyboardInterrupt":
        with pytest.raises(KeyboardInterrupt):
            plugins.load("mobilerun.cli", "exiting")
    else:
        result = CliRunner().invoke(cli, ["plugins", "list", "--check", "--json"])
        assert result.exit_code == 0
        assert json.loads(result.output)[0]["status"] == "broken"
        assert "private-canary" not in result.output


@pytest.mark.parametrize(
    "group,name",
    [
        ("mobilerun.cli", "agent"),
        ("mobilerun.cli", "other"),
    ],
)
def test_missing_plugin_message_names_plugin_and_only_agent_has_hint(
    monkeypatch, group, name
):

    monkeypatch.setattr(plugins, "discover", lambda group: {})
    with pytest.raises(plugins.MissingPlugin) as caught:
        plugins.load(group, name)
    message = str(caught.value)
    assert f"Command '{name}' is not installed." in message
    assert (
        "Install the mobilerun-agents add-on (see README: Agent tasks)." in message
    ) == (name == "agent")
    assert "pip install" not in message


def test_broken_first_party_plugin_names_distribution_without_exception(
    monkeypatch, make_entry
):

    entry = make_entry("mcp", ValueError("secret-value"))
    entry.dist = SimpleNamespace(metadata={"Name": "mobilerun"})
    monkeypatch.setattr(plugins, "discover", lambda group: {"mcp": entry})
    result = CliRunner().invoke(cli, ["mcp"])
    assert (
        "Plugin 'mcp' from 'mobilerun' failed to load; reinstall 'mobilerun'."
        in result.output
    )
    assert "secret-value" not in result.output


def test_builtin_wins_over_plugin(monkeypatch, make_entry):

    entry = make_entry("doctor", RuntimeError("must not load"))
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [entry])
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert entry.loads == 0
    assert result.output.count("  doctor ") == 1


def test_removed_alias_name_is_available_to_plugin(monkeypatch, make_entry):

    @click.command()
    def run():
        click.echo("plugin run")

    entry = make_entry("run", run)
    entry.dist = SimpleNamespace(metadata={"Name": "demo-plugin"}, version="1")
    monkeypatch.setattr(
        plugins.metadata,
        "entry_points",
        lambda *, group: [entry] if group == "mobilerun.cli" else [],
    )
    result = CliRunner().invoke(cli, ["run"])
    assert result.exit_code == 0 and "plugin run" in result.output
    result = CliRunner().invoke(cli, ["plugins", "list", "--json"])
    assert json.loads(result.output)[0]["status"] == "not checked"


def test_plugin_list_is_lazy_and_reports_shadowed_and_check_status(
    monkeypatch, make_entry
):

    good = make_entry("extra", click.Command("extra"))
    bad = make_entry("bad", ValueError("sensitive"))
    shadow = make_entry("doctor", click.Command("doctor"))
    invalid = make_entry("not_command", lambda **kwargs: None)
    all_entries = (good, bad, shadow, invalid)
    for entry in all_entries:
        entry.dist = SimpleNamespace(metadata={"Name": "demo-plugin"}, version="1.2")

    def entries(*, group):
        return all_entries if group == "mobilerun.cli" else []

    monkeypatch.setattr(plugins.metadata, "entry_points", entries)
    result = CliRunner().invoke(cli, ["plugins", "list", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)
    assert {(row["distribution"], row["version"]) for row in rows} == {
        ("demo-plugin", "1.2")
    }
    assert {row["name"]: row["status"] for row in rows} == {
        "extra": "not checked",
        "bad": "not checked",
        "doctor": "shadowed",
        "not_command": "not checked",
    }
    assert sum(entry.loads for entry in all_entries) == 0
    result = CliRunner().invoke(cli, ["plugins", "list", "--json", "--check"])
    assert result.exit_code == 0, result.output
    assert {row["name"]: row["status"] for row in json.loads(result.output)} == {
        "extra": "ok",
        "bad": "broken",
        "doctor": "shadowed",
        "not_command": "broken",
    }
    assert "sensitive" not in result.output
    assert shadow.loads == 0
    assert CliRunner().invoke(cli, ["--help"]).exit_code == 0


def test_plugin_check_reports_incompatible_module_as_broken(monkeypatch):
    module = ModuleType("example_plugin")
    module.PLUGIN_API_VERSION = 2
    entry = Entry("example", click.Command("example"), module=module.__name__)
    entry.dist = SimpleNamespace(metadata={"Name": "demo-plugin"}, version="1.2")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        plugins.metadata,
        "entry_points",
        lambda *, group: [entry] if group == "mobilerun.cli" else [],
    )
    result = CliRunner().invoke(cli, ["plugins", "list", "--json", "--check"])

    assert result.exit_code == 0, result.output
    [row] = json.loads(result.output)
    assert row["status"] == "broken"
    assert entry.loads == 0


def test_first_party_plugin_wins_duplicate_and_list_agrees(monkeypatch):

    first = Entry("extra", click.Command("extra"))
    other = Entry("extra", click.Command("other"))
    first.dist = SimpleNamespace(metadata={"Name": "mobilerun"}, version="1")
    other.dist = SimpleNamespace(metadata={"Name": "other"}, version="1")
    monkeypatch.setattr(
        plugins.metadata,
        "entry_points",
        lambda *, group: [other, first] if group == "mobilerun.cli" else [],
    )
    assert plugins.discover("mobilerun.cli")["extra"] is first
    result = CliRunner().invoke(cli, ["plugins", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert {
        row["distribution"]: row["status"] for row in json.loads(result.stdout)
    } == {"mobilerun": "not checked", "other": "shadowed"}


def test_first_party_commands_are_entry_points():
    from mobilerun.addons.plugins import discover
    from mobilerun.addons.settings import CLI_ENTRY_POINT_GROUP

    entries = discover(CLI_ENTRY_POINT_GROUP)
    assert {"mcp", "skills"} <= entries.keys()
    assert all(
        entries[name].dist.metadata["Name"].lower() == "mobilerun"
        for name in ("mcp", "skills")
    )
    for name in ("mcp", "skills"):
        result = CliRunner().invoke(cli, [name, "--help"])
        assert result.exit_code == 0, result.output


def test_bundled_entry_modules_declare_supported_plugin_api_version():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    for entries in project["entry-points"].values():
        for value in entries.values():
            module = import_module(value.split(":", 1)[0])
            declared = vars(module).get("PLUGIN_API_VERSION")
            assert (
                type(declared) is int and declared == SUPPORTED_PLUGIN_API_VERSION
            ), f"{value} declares {declared!r}; expected {SUPPORTED_PLUGIN_API_VERSION}"


def test_fake_agent_entry_point_is_discovered(monkeypatch):
    from importlib import metadata

    from mobilerun.cli.base import menu

    @click.group()
    def agent():
        pass

    @agent.command()
    @click.argument("task")
    def run(task):
        click.echo(f"run:{task}")

    @agent.group()
    def llm():
        pass

    @llm.command()
    def configure():
        click.echo("configured")

    @llm.group()
    def login():
        pass

    module = ModuleType("fake_agent_plugin")
    module.PLUGIN_API_VERSION = 1
    module.agent = agent
    monkeypatch.setitem(sys.modules, module.__name__, module)
    entry = metadata.EntryPoint(
        name="agent", value="fake_agent_plugin:agent", group="mobilerun.cli"
    )
    original = plugins.metadata.entry_points

    def entries(*args, **kwargs):
        found = list(original(*args, **kwargs))
        if kwargs.get("group") == "mobilerun.cli":
            return [item for item in found if item.name != "agent"] + [entry]
        return found

    monkeypatch.setattr(plugins.metadata, "entry_points", entries)
    runner = CliRunner()
    help_result = runner.invoke(cli, ["--help"])
    assert help_result.exit_code == 0, help_result.output
    assert "  agent " in help_result.output
    assert 'mobilerun agent run "open settings"' in help_result.output
    ctx = click.Context(cli, info_name="mobilerun")
    completions = {item.value for item in cli.shell_complete(ctx, "")}
    assert "agent" in completions and not {"run", "configure"} & completions

    choices = []
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(
        menu,
        "select_prompt",
        lambda message, items: choices.extend(items) or "__back__",
    )
    result = runner.invoke(cli, [])
    assert result.exit_code == 0, result.output
    assert "agent" in [item.value for item in choices]
    for args, expected in (
        (["agent", "run", "task"], "run:task"),
        (["agent", "llm", "configure"], "configured"),
    ):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert expected in result.output


def test_missing_addon_is_hidden_and_explicit_invocation_has_hint(monkeypatch):
    from mobilerun.cli.base import menu

    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [])
    choices = []
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(
        menu,
        "select_prompt",
        lambda message, items: choices.extend(item.value for item in items)
        or "__back__",
    )
    runner = CliRunner()
    for args in ([], ["--help"]):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert "  agent " not in result.output
        assert 'mobilerun agent run "open settings"' not in result.output
    assert "agent" not in choices
    assert "agent" not in {
        item.value for item in cli.shell_complete(click.Context(cli), "")
    }
    result = runner.invoke(cli, ["agent", "--help"])
    assert result.exit_code != 0
    assert (
        "Install the mobilerun-agents add-on (see README: Agent tasks)."
        in result.output
    )
    assert "pip install" not in result.output
