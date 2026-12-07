"""Optional plugin discovery, CLI dispatch and base/add-on isolation."""

import json
import os
import shutil
import subprocess
import sys
import tomllib
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import EntryPoint
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from mobilerun.addons import plugins
from mobilerun.cli.app import _run_agent_macro, cli
from mobilerun.config.user_config import MobileConfig
from mobilerun.core.operator import Operator
from mobilerun.errors import PluginAPIVersionError
from mobilerun.version import PLUGIN_API_VERSION as SUPPORTED_PLUGIN_API_VERSION
from tests.support.paths import REPO_ROOT

PLUGIN_API_VERSION = 1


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


@pytest.mark.parametrize(
    "declaration,error_type,message",
    [
        ("2", PluginAPIVersionError, "declared 2; supported version: 1"),
        ("1", click.ClickException, "failed to load"),
        ("int('1')", PluginAPIVersionError, "declared not an integer"),
    ],
)
def test_load_validates_source_before_module_execution(
    monkeypatch, tmp_path, declaration, error_type, message
):
    marker = tmp_path / "executed"
    (tmp_path / "source_plugin.py").write_text(
        f"PLUGIN_API_VERSION = {declaration}\n"
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "raise RuntimeError('broken plugin')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("example", "source_plugin:command", "mobilerun.cli")
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [entry])
    with pytest.raises(error_type, match=message):
        plugins.load("mobilerun.cli", "example")
    assert marker.exists() is (error_type is click.ClickException)


@pytest.mark.parametrize(
    "rebind",
    [
        "PLUGIN_API_VERSION = 1",
        "if False:\n    PLUGIN_API_VERSION = 2",
        "PLUGIN_API_VERSION += 1",
        "del PLUGIN_API_VERSION",
        "PLUGIN_API_VERSION: int = 2",
        "for PLUGIN_API_VERSION in ():\n    pass",
        "with object() as PLUGIN_API_VERSION:\n    pass",
        "try:\n    pass\nexcept Exception as PLUGIN_API_VERSION:\n    pass",
        "import sys as PLUGIN_API_VERSION",
        "def update():\n    global PLUGIN_API_VERSION\n    PLUGIN_API_VERSION = 2",
        "match None:\n    case PLUGIN_API_VERSION:\n        pass",
    ],
)
def test_source_rejects_rebinding_declared_plugin_version(
    monkeypatch, tmp_path, rebind
):
    module = "rebinding_plugin"
    source = tmp_path / f"{module}.py"
    declaration = "PLUGIN_API_VERSION = 1\ncommand = object()\n"
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("example", f"{module}:command", "mobilerun.cli")
    source.write_text(declaration + rebind + "\n")
    try:
        with pytest.raises(PluginAPIVersionError, match="declared more than once"):
            plugins.load_entry(entry)
        assert module not in sys.modules
        source.write_text(declaration)
        assert plugins.load_entry(entry) is sys.modules[module].command
    finally:
        sys.modules.pop(module, None)


@pytest.mark.parametrize("package_module", [False, True])
def test_source_is_checked_before_dotted_parent_import(
    monkeypatch, tmp_path, package_module
):
    package = tmp_path / "dotted_plugin"
    package.mkdir()
    parent = package / "__init__.py"
    parent.write_text("raise AssertionError('parent executed')\n")
    source = package / "commands.py"
    if package_module:
        source = package / "commands" / "__init__.py"
        source.parent.mkdir()
    source.write_text("PLUGIN_API_VERSION = 2\ncommand = 'works'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("example", "dotted_plugin.commands:command", "mobilerun.cli")
    try:
        with pytest.raises(PluginAPIVersionError, match="declared 2"):
            plugins.load_entry(entry)
        assert "dotted_plugin" not in sys.modules
        parent.write_text("# Compatible parent\n")
        source.write_text("PLUGIN_API_VERSION = 1\ncommand = 'works'\n")
        assert plugins.load_entry(entry) == "works"
    finally:
        sys.modules.pop("dotted_plugin.commands", None)
        sys.modules.pop("dotted_plugin", None)


@pytest.mark.parametrize("loaded", [False, True])
def test_version_is_read_from_the_resolved_module_not_distribution(
    monkeypatch, tmp_path, loaded
):
    name = "shadowed_plugin"
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / f"{name}.py").write_text(
        "PLUGIN_API_VERSION = 1\ncommand = 'installed'\n"
    )
    shadow = tmp_path / f"{name}.py"
    shadow.write_text("PLUGIN_API_VERSION = 2\ncommand = 'shadow'\n")
    monkeypatch.syspath_prepend(str(installed))
    if loaded:
        module = ModuleType(name)
        module.__file__ = str(shadow)
        module.PLUGIN_API_VERSION = 2
        module.command = "shadow"
        monkeypatch.setitem(sys.modules, name, module)
    else:
        monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("example", f"{name}:command", "mobilerun.cli")._for(
        SimpleNamespace(
            files=[shadow.name],
            locate_file=installed.joinpath,
            metadata={"Name": "example"},
        )
    )
    try:
        with pytest.raises(PluginAPIVersionError, match="declared 2"):
            plugins.load_entry(entry)
        if not loaded:
            assert name not in sys.modules
        else:
            shadow.write_text("PLUGIN_API_VERSION = 1\n")
            module.PLUGIN_API_VERSION = 1
            assert plugins.load_entry(entry) == "shadow"
    finally:
        sys.modules.pop(name, None)


def test_nested_namespace_is_checked_before_any_module_executes(monkeypatch, tmp_path):
    package = tmp_path / "namespace_host"
    namespace = package / "nested" / "deeper"
    namespace.mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('parent executed')\n")
    (namespace / "commands.py").write_text(
        "PLUGIN_API_VERSION = 2\nraise AssertionError('entry executed')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    name = "namespace_host.nested.deeper.commands"
    entry = EntryPoint("example", f"{name}:command", "mobilerun.cli")
    try:
        with pytest.raises(PluginAPIVersionError, match="declared 2"):
            plugins.load_entry(entry)
        assert "namespace_host" not in sys.modules
        assert name not in sys.modules
    finally:
        for module in (
            name,
            "namespace_host.nested.deeper",
            "namespace_host.nested",
            "namespace_host",
        ):
            sys.modules.pop(module, None)


@pytest.mark.parametrize("runtime_version", [1, 2])
def test_parent_cannot_swap_validated_entry_origin(
    monkeypatch, tmp_path, runtime_version
):
    parent = tmp_path / "swapping_plugin"
    parent.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (parent / "__init__.py").write_text(f"__path__ = [{str(other)!r}]\n")
    (parent / "commands.py").write_text(
        "PLUGIN_API_VERSION = 1\ncommand = 'original'\n"
    )
    (other / "commands.py").write_text(
        f"PLUGIN_API_VERSION = {runtime_version}\ncommand = 'swapped'\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    name = "swapping_plugin.commands"
    try:
        with pytest.raises(PluginAPIVersionError):
            plugins.load_entry(
                EntryPoint("example", f"{name}:command", "mobilerun.cli")
            )
    finally:
        sys.modules.pop(name, None)
        sys.modules.pop("swapping_plugin", None)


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


def test_export_is_resolved_on_validated_module_even_if_cache_changes(
    monkeypatch, tmp_path
):
    name = "cache_swapping_plugin"
    (tmp_path / f"{name}.py").write_text(
        "import sys\nfrom types import ModuleType\n"
        "PLUGIN_API_VERSION = 1\ncommand = 'validated'\n"
        "replacement = ModuleType(__name__)\n"
        "replacement.PLUGIN_API_VERSION = 2\nreplacement.command = 'swapped'\n"
        "class Swapper(ModuleType):\n"
        "    def __getattribute__(self, attr):\n"
        "        if attr == '__file__':\n"
        "            sys.modules[__name__] = replacement\n"
        "        return super().__getattribute__(attr)\n"
        "sys.modules[__name__].__class__ = Swapper\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        entry = EntryPoint("example", f"{name}:command", "mobilerun.cli")
        assert plugins.load_entry(entry) == "validated"
        assert sys.modules[name].command == "swapped"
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


def test_unreadable_source_path_falls_back_to_loader(monkeypatch, tmp_path):
    from pathlib import Path

    source = tmp_path / "unreadable_plugin.py"
    source.write_text(
        "PLUGIN_API_VERSION = 2\nraise AssertionError('module executed')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    entry = EntryPoint("example", "unreadable_plugin:command", "mobilerun.cli")._for(
        SimpleNamespace(
            files=[source.name],
            locate_file=tmp_path.joinpath,
            metadata={"Name": "example"},
        )
    )
    read_bytes = Path.read_bytes

    def unreadable(path):
        if path == source:
            raise OSError("read failed")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    with pytest.raises(PluginAPIVersionError, match="declared 2"):
        plugins.load_entry(entry)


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
    with pytest.raises(
        click.ClickException, match="Install the mobilerun-agents add-on"
    ):
        _run_agent_macro(None, None, config_path=None)
    broken = make_entry("agent", ValueError("secret-value"))
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [broken])
    result = CliRunner().invoke(cli, ["agent"])
    assert result.exit_code != 0
    assert "secret-value" not in result.output
    assert "plugin" in result.output.lower()


@pytest.mark.parametrize(
    "group,name",
    [
        ("mobilerun.cli", "agent"),
        ("mobilerun.cli", "agent_macro"),
        ("mobilerun.operators", "agent_macro"),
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
        "Install the mobilerun-agents add-on (see README: Agent add-on)." in message
    ) == (name == "agent")
    assert "pip install" not in message


def test_broken_first_party_plugin_names_distribution_without_exception(
    monkeypatch, make_entry
):

    entry = make_entry("macro", ValueError("secret-value"))
    entry.dist = SimpleNamespace(metadata={"Name": "mobilerun"})
    monkeypatch.setattr(plugins, "discover", lambda group: {"macro": entry})
    result = CliRunner().invoke(cli, ["macro"])
    assert (
        "Plugin 'macro' from 'mobilerun' failed to load; reinstall 'mobilerun'."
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


def test_replay_handoff_passes_plain_options(monkeypatch, make_entry):

    received = {}

    def handoff(**kwargs):
        received.update(kwargs)

    entry = make_entry("agent_macro", handoff)
    monkeypatch.setattr(plugins.metadata, "entry_points", lambda *, group: [entry])
    _run_agent_macro("openai", "model", config_path="file", path="macro")
    assert received == {
        "provider": "openai",
        "model": "model",
        "config_path": "file",
        "path": "macro",
    }


def test_base_python_has_no_addon_module_paths():

    root = REPO_ROOT / "mobilerun"
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if "mobilerun.agents" in (source := path.read_text())
        or (
            path.relative_to(root).as_posix()
            not in {"utils/paths.py", "core/operator/base.py"}
            and "mobilerun_agents" in source
        )
    ]
    assert offenders == []


def test_plugin_list_is_lazy_and_reports_shadowed_and_check_status(
    monkeypatch, make_entry
):

    good = make_entry("extra", click.Command("extra"))
    bad = make_entry("bad", ValueError("sensitive"))
    shadow = make_entry("doctor", click.Command("doctor"))
    operator = make_entry("inventory", type("Inventory", (Operator,), {}))
    invalid = make_entry("not_operator", lambda **kwargs: None)
    broken = make_entry("broken_operator", ImportError("sensitive"))
    handoff = make_entry("agent_macro", lambda **kwargs: None)
    all_entries = (good, bad, shadow, operator, invalid, broken, handoff)
    for entry in all_entries:
        entry.dist = SimpleNamespace(metadata={"Name": "demo-plugin"}, version="1.2")

    def entries(*, group):
        return {
            "mobilerun.cli": [good, bad, shadow],
            "mobilerun.operators": [operator, invalid, broken],
            "mobilerun.macro_handoff": [handoff],
        }[group]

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
        "inventory": "not checked",
        "not_operator": "not checked",
        "broken_operator": "not checked",
        "agent_macro": "not checked",
    }
    assert sum(entry.loads for entry in all_entries) == 0
    result = CliRunner().invoke(cli, ["plugins", "list", "--json", "--check"])
    assert result.exit_code == 0, result.output
    assert {row["name"]: row["status"] for row in json.loads(result.output)} == {
        "extra": "ok",
        "bad": "broken",
        "doctor": "shadowed",
        "inventory": "ok",
        "not_operator": "broken",
        "broken_operator": "broken",
        "agent_macro": "ok",
    }
    assert "sensitive" not in result.output
    assert shadow.loads == 0
    assert CliRunner().invoke(cli, ["--help"]).exit_code == 0


@pytest.mark.parametrize(
    "expected_group,target",
    [
        ("mobilerun.cli", click.Command("example")),
        ("mobilerun.macro_handoff", lambda **kwargs: None),
        ("mobilerun.operators", type("Inventory", (Operator,), {})),
    ],
)
def test_plugin_check_reports_incompatible_module_as_broken(
    monkeypatch, expected_group, target
):
    module = ModuleType("example_plugin")
    module.PLUGIN_API_VERSION = 2
    entry = Entry("example", target, module=module.__name__)
    entry.dist = SimpleNamespace(metadata={"Name": "demo-plugin"}, version="1.2")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        plugins.metadata,
        "entry_points",
        lambda *, group: [entry] if group == expected_group else [],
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
    assert {"macro", "mcp", "skills"} <= entries.keys()
    assert all(
        entries[name].dist.metadata["Name"].lower() == "mobilerun"
        for name in ("macro", "mcp", "skills")
    )
    for name in ("macro", "mcp", "skills"):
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


def test_fake_addon_operator_and_macro_handoff(monkeypatch, tmp_path, make_entry):
    from importlib import metadata

    from mobilerun_core import AsyncMobilerun

    from mobilerun.config.loader import ConfigLoader
    from mobilerun.config.user_config import MobileConfig
    from mobilerun.core.extensions import Extension
    from mobilerun.core.operator import load_operator
    from mobilerun.macro import MacroOperator
    from mobilerun.macro.cli.replay import run_replay
    from tests.support.devices import FakeDriver, fake_device
    from tests.support.macro import write_macro

    class Inventory(Operator):
        pass

    driver = FakeDriver()

    async def open_target(run, target, *, backend, **kwargs):
        assert target == "fake"
        assert backend == "local-android-adb"
        return fake_device(driver=driver)

    config = MobileConfig()
    config.device.auto_setup = False
    monkeypatch.setattr(ConfigLoader, "load", lambda _: config)
    monkeypatch.setattr(AsyncMobilerun, "connect", open_target)

    received = {}

    def replay_handoff(*, provider, model, **options):
        received.update(options)
        run_replay(MacroOperator, **options)

    operator = make_entry("inventory", Inventory)
    stale = make_entry("agent_macro", AssertionError("legacy handoff loaded"))
    handoff = make_entry("agent_macro", replay_handoff)
    original = metadata.entry_points
    groups_read = []

    def entries(*, group):
        groups_read.append(group)
        if group == "mobilerun.operators":
            return [operator, stale]
        if group == "mobilerun.macro_handoff":
            return [handoff]
        return original(group=group)

    monkeypatch.setattr(plugins.metadata, "entry_points", entries)
    extension = Extension()
    assert load_operator("inventory")(extensions=[extension]).extensions == (extension,)
    assert groups_read == ["mobilerun.operators"]
    groups_read.clear()
    path = write_macro(tmp_path)
    result = CliRunner().invoke(
        cli,
        ["macro", "replay", str(path), "--on-mismatch", "agent", "--android", "fake"],
    )
    assert result.exit_code == 0, result.output
    assert received["path"] == str(path)
    assert "Replay completed" in result.output
    assert [call for call in driver.calls if call[0] == "tap"] == [
        ("tap", (10, 20), {})
    ]
    assert handoff.loads == 1
    assert stale.loads == 0
    assert set(groups_read) == {"mobilerun.cli", "mobilerun.macro_handoff"}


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


@pytest.mark.parametrize("mode", ["present", "blocked", "absent"])
def test_interactive_menu_uses_available_agent_epilog(mode):
    if mode == "present" and find_spec("mobilerun_agents") is None:
        pytest.skip("present-state test requires the agents add-on")
    script = """
import importlib.abc, sys
from click.testing import CliRunner
from mobilerun.addons import plugins
from mobilerun.cli.base import menu
from mobilerun.cli.app import cli
mode = sys.argv[1]
if mode != "present":
    plugins.discover = lambda group: {}
if mode == "absent":
    sys.modules["mobilerun_agents"] = None
elif mode == "blocked":
    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in {"mobilerun.agents", "mobilerun_agents"}:
                raise ModuleNotFoundError(name=fullname)
    sys.meta_path.insert(0, Block())
menu.is_interactive = lambda: True
choices = []
def select(message, items):
    choices.extend(item.value for item in items)
    return "__back__"
menu.select_prompt = select
result = CliRunner().invoke(cli, [])
assert result.exit_code == 0, result.output
assert ("agent" in choices) == (mode == "present"), choices
assert ('mobilerun agent run "open settings"' in result.output) == (mode == "present"), result.output
"""
    result = subprocess.run(
        [sys.executable, "-c", script, mode], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("absent", [True, False])
def test_root_visibility_epilog_and_completion_follow_addon(absent):
    if not absent and find_spec("mobilerun_agents") is None:
        pytest.skip("present-state test requires the agents add-on")
    script = """
import importlib.abc
import sys
if sys.argv[1] == "True":
    class BlockAgents(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith(("mobilerun.agents", "mobilerun_agents")):
                raise ModuleNotFoundError("blocked", name=fullname)
    sys.meta_path.insert(0, BlockAgents())
import click
from click.testing import CliRunner
from mobilerun.addons import plugins
if sys.argv[1] == "True":
    plugins.discover = lambda group: {}
from mobilerun.cli.app import cli
result = CliRunner().invoke(cli, ["--help"])
assert result.exit_code == 0, result.output
present = sys.argv[1] == "False"
ctx = click.Context(cli, info_name="mobilerun")
assert ("agent" in cli.list_commands(ctx)) == present
assert ("  agent " in result.output) == present
assert ('mobilerun agent run "open settings"' in result.output) == present
completions = [item.value for item in cli.shell_complete(ctx, "")]
assert ("agent" in completions) == present
assert "run" not in completions and "configure" not in completions
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(absent)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "operation",
    [
        "cli:agent,--help",
        "macro",
    ],
)
def test_missing_agents_is_actionable_in_a_fresh_process(operation):
    script = """
import importlib
import importlib.abc
import sys

class BlockAgents(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("mobilerun.agents", "mobilerun_agents")):
            raise ModuleNotFoundError("blocked", name=fullname)

sys.meta_path.insert(0, BlockAgents())
from mobilerun.addons import plugins
plugins.discover = lambda group: {}
operation = sys.argv[1]
try:
    if operation.startswith("cli:"):
        from click.testing import CliRunner
        from mobilerun.cli.app import cli
        result = CliRunner().invoke(cli, operation[4:].split(","))
        assert result.exit_code != 0
        message = result.output
    elif operation == "macro":
        from mobilerun.cli.app import _run_agent_macro
        _run_agent_macro(None, None)
    elif operation == "export":
        import mobilerun
        mobilerun.MobileAgent
    else:
        importlib.import_module(operation[7:])
except ModuleNotFoundError as error:
    message = str(error)
assert "Install the mobilerun-agents add-on (see README: Agent add-on)." in message, message
assert "pip install" not in message, message
"""
    result = subprocess.run(
        [sys.executable, "-c", script, operation],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_agents_from_another_path_are_discoverable(tmp_path):
    base = tmp_path / "base"
    addon = tmp_path / "addon"
    shutil.copytree(
        REPO_ROOT / "mobilerun",
        base / "mobilerun",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    agents = addon / "mobilerun_agents"
    agents.mkdir(parents=True)
    (agents / "__init__.py").write_text("MARKER = 42\n")
    (addon / "mobilerun" / "agents").mkdir(parents=True)  # Obsolete namespace portion.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(base), str(addon)))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from importlib.util import find_spec; import mobilerun_agents; "
            "assert mobilerun_agents.MARKER == 42; assert find_spec('mobilerun.agents') is None",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_shared_config_round_trips_raw_optional_sections_without_mutating_input():
    data = {
        "_version": 8,
        "device": {"serial": "test"},
        "agent": {"max_steps": 3, "manager": {"stateless": True}},
        "llm_profiles": {"manager": {"provider": "GoogleGenAI", "model": "test"}},
        "mcp": {"enabled": True, "servers": {"local": {"command": "echo"}}},
        "credentials": {"enabled": True, "file_path": "credentials.yaml"},
        "tools": {"disabled_tools": []},
    }
    original = deepcopy(data)
    shared = MobileConfig.from_dict(data)
    for section in ("agent", "llm_profiles", "mcp", "credentials", "tools"):
        assert shared.to_dict()[section] == data[section]
    assert data == original
