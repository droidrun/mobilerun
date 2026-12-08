"""Public Python and CLI contracts: exports, imports, and command names."""

import asyncio
import importlib.util
import inspect
import subprocess
import sys

import pytest
from click.testing import CliRunner

from mobilerun.cli.app import cli

CORE_EXPORTS = {
    "Workspace": "workspace",
    "CloudFixedProxy": "proxy.cloud_fixed",
    "CloudRotatingProxy": "proxy.cloud_rotating",
    "CloudSocks5Proxy": "proxy.cloud_socks5",
}


def test_webhook_contract_is_exported_from_its_package():
    from mobilerun.core import webhooks

    assert "Webhooks" in webhooks.__all__
    assert issubclass(webhooks.CloudWebhooks, webhooks.Webhooks)


def test_exact_root_and_core_exports():
    import mobilerun
    import mobilerun.core
    import mobilerun.core.proxy
    from mobilerun import PLUGIN_API_VERSION
    from mobilerun.version import PLUGIN_API_VERSION as declared_plugin_api_version

    assert set(mobilerun.core.__all__) == set(CORE_EXPORTS)
    assert set(mobilerun.__all__) == CORE_EXPORTS.keys() | {
        "__version__",
        "DeviceConfig",
        "LoggingConfig",
        "MobileConfig",
        "PLUGIN_API_VERSION",
    }
    assert type(PLUGIN_API_VERSION) is int
    assert PLUGIN_API_VERSION == declared_plugin_api_version
    for name in {
        "Device",
        "AndroidDevice",
        "CloudDevice",
        "IOSDevice",
        "RemoteDevice",
        "DevicePool",
        "RecordingDevice",
        "StealthDevice",
        "AndroidDriver",
        "DeviceDriver",
        "RecordingDriver",
        "VisualRemoteDevice",
        "TelemetryConfig",
        "TracingConfig",
    }:
        assert not hasattr(mobilerun, name)
        assert not hasattr(mobilerun.core, name)
    for prefix in ("Rotating", "Fixed", "Socks5", "Http"):
        name = prefix + "Proxy"
        assert not hasattr(mobilerun, name)
        assert not hasattr(mobilerun.core, name)
        assert not hasattr(mobilerun.core.proxy, name)


def test_legacy_agent_root_export_is_absent():
    import mobilerun

    assert "MobileAgentState" not in mobilerun.__all__
    with pytest.raises(AttributeError):
        _ = mobilerun.MobileAgentState


def test_workspace_operations_use_bound_connection_settings():
    from mobilerun import Workspace

    expected = {
        "upload_file",
        "list_files",
        "download_file",
        "delete_file",
        "upload_app",
        "list_apps",
        "get_app",
        "delete_app",
        "push_file",
        "pull_file",
    }
    assert {name for name in vars(Workspace) if not name.startswith("_")} == expected
    paid = {"upload_file", "pull_file", "upload_app"}
    for name in expected:
        parameters = inspect.signature(getattr(Workspace, name)).parameters
        assert not {"api_key", "base_url", "client"}.intersection(parameters), name
        if name in paid:
            assert "billing" in parameters, name
            assert parameters["billing"].kind is inspect.Parameter.KEYWORD_ONLY, name
            assert parameters["billing"].default is None, name
        else:
            assert "billing" in parameters, name
            assert parameters["billing"].kind is inspect.Parameter.KEYWORD_ONLY, name
            assert parameters["billing"].default is None, name


@pytest.mark.parametrize("suffix", ["telemetry", "credential_manager"])
def test_unadvertised_module_path_is_absent(suffix):
    assert importlib.util.find_spec("mobilerun." + suffix) is None


def test_legacy_mcp_modules_are_absent():
    assert importlib.util.find_spec("mobilerun.mcp.adapter") is None
    assert importlib.util.find_spec("mobilerun.mcp.client") is None


@pytest.mark.parametrize(
    "name",
    ["droidrun", "mobilerun.agent", "mobilerun.config_manager", "mobilerun.tools"],
)
def test_removed_imports(name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(name)


def test_removed_root_export_alias():
    import mobilerun

    with pytest.raises(AttributeError):
        _ = mobilerun.MacroPlayer


def test_removed_base_config_legacy_name():
    from mobilerun.config import user_config

    assert not hasattr(user_config, "DroidConfig")


def test_library_import_does_not_install_logging_handler():
    run_python(
        "import mobilerun, logging; assert not logging.getLogger('mobilerun').handlers"
    )


def run_python(code: str) -> None:
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )


@pytest.mark.parametrize(
    "statement",
    ["import mobilerun", "import mobilerun.models", "from mobilerun import Workspace"],
)
def test_simple_import_does_not_load_backends(statement: str) -> None:
    run_python(f"""
import sys
{statement}
for prefix in ('mobilerun_sdk', 'adbutils', 'async_adbutils', 'httpx', 'PIL',
               'mobilerun_core_local', 'mobilerun.clients.cloud.transport.client'):
    loaded = [name for name in sys.modules if name == prefix or name.startswith(prefix + '.')]
    assert not loaded, (prefix, loaded)
""")


def test_public_exports_resolve_to_original_objects() -> None:
    import mobilerun
    import mobilerun.core

    namespace: dict[str, object] = {}
    exec("from mobilerun import *", namespace)
    assert set(mobilerun.__all__) <= set(dir(mobilerun))
    assert set(mobilerun.core.__all__) <= set(dir(mobilerun.core))
    for name in mobilerun.__all__:
        assert namespace[name] is getattr(mobilerun, name) is not None
    for name, module in CORE_EXPORTS.items():
        defining_module = importlib.import_module(f"mobilerun.core.{module}")
        assert getattr(mobilerun, name) is getattr(mobilerun.core, name)
        assert getattr(mobilerun, name) is getattr(defining_module, name)
        if module.startswith("proxy."):
            assert getattr(mobilerun, name) is getattr(mobilerun.core.proxy, name)


@pytest.mark.parametrize("option", ["--help", "--version"])
def test_root_info_does_not_load_prompt_libraries(option: str) -> None:
    run_python(f"""
import sys
from click.testing import CliRunner
from mobilerun.cli.app import cli
assert CliRunner().invoke(cli, [{option!r}]).exit_code == 0
assert 'InquirerPy' not in sys.modules
assert 'prompt_toolkit' not in sys.modules
""")


def test_prompt_and_path_helpers_live_in_utils():
    prompts = importlib.import_module("mobilerun.utils.prompts")
    paths = importlib.import_module("mobilerun.utils.paths")
    assert (
        prompts.PromptLoader.render_template("Hello {{ name }}", {"name": "world"})
        == "Hello world"
    )
    assert paths.PathResolver.resolve(".").exists()
    assert callable(prompts.PromptLoader.load_prompt)


def test_async_prompt_loader_renders_file(tmp_path):
    from mobilerun.utils.prompts import PromptLoader

    template = tmp_path / "prompt.jinja2"
    template.write_text("Hello {{ name }}", encoding="utf-8")
    assert (
        asyncio.run(PromptLoader.load_prompt(str(template), {"name": "Ada"}))
        == "Hello Ada"
    )


@pytest.mark.parametrize(
    "command",
    [
        "configure",
        "devices",
        "login",
        "logout",
        "whoami",
        "connect",
        "disconnect",
        "setup",
        "ping",
        "auth",
        "number sms",
        "device screenshot",
        "device ui",
        "device tap",
        "device swipe",
        "device long-press",
        "device type",
        "device press",
        "device apps",
        "device start",
        "device action",
    ],
)
def test_removed_cli_alias(command):
    path = command.split()
    result = CliRunner().invoke(cli, [*path, "--help"])
    assert result.exit_code == 2
    assert f"No such command '{path[-1]}'" in result.output


def test_unknown_alias_suggests_current_command():
    result = CliRunner().invoke(cli, ["devices"])
    assert "Did you mean 'device'?" in result.output


@pytest.mark.parametrize(
    "path",
    [
        ["account", "login"],
        ["account", "logout"],
        ["account", "status"],
        ["device", "list"],
        ["device", "connect"],
        ["device", "disconnect"],
        ["device", "setup"],
        ["device", "ping"],
        ["device", "input", "tap"],
    ],
)
def test_current_command_help(path):
    result = CliRunner().invoke(cli, [*path, "--help"])
    assert result.exit_code == 0, result.output
