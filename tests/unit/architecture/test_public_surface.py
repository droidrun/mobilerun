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
    "Tasks": "operator.tasks",
    "Workspace": "workspace",
    "CloudFixedProxy": "proxy",
    "CloudRotatingProxy": "proxy",
    "CloudSocks5Proxy": "proxy",
}

# Only on `mobilerun.core`: core's domain types.
CORE_ONLY_EXPORTS = {
    "PhoneNumber": "mobilerun_core.domains",
    "PhoneNumbers": "mobilerun_core.domains",
    "Proxy": "mobilerun_core.domains",
    "Proxies": "mobilerun_core.domains",
    "Mailbox": "mobilerun_core.domains",
    "Credential": "mobilerun_core.domains",
    "ResourceRef": "mobilerun_core.domains",
}


@pytest.mark.parametrize(("name", "module"), CORE_ONLY_EXPORTS.items())
def test_core_exports_the_adapters_and_domain_types_by_identity(name, module):
    import mobilerun
    import mobilerun.core

    assert getattr(mobilerun.core, name) is getattr(
        importlib.import_module(module), name
    )
    assert not hasattr(mobilerun, name)


@pytest.mark.parametrize(
    ("package", "base", "domain", "implementations"),
    [
        ("mailbox", "Mailbox", "Mailbox", ("CloudMailbox",)),
        ("phone_number", "PhoneNumber", "PhoneNumber", ("CloudPhoneNumber",)),
        (
            "proxy",
            "Proxy",
            "Proxy",
            ("CloudFixedProxy", "CloudRotatingProxy", "CloudSocks5Proxy"),
        ),
        (
            "credentials",
            "CredentialProvider",
            "Credential",
            (
                "CloudCredentials",
                "DictCredentials",
                "EnvCredentials",
                "FileCredentials",
            ),
        ),
    ],
)
def test_framework_extension_bases_are_distinct_from_core_domains(
    package: str, base: str, domain: str, implementations: tuple[str, ...]
) -> None:
    import mobilerun.core
    from mobilerun.core.extensions import Extension

    module = importlib.import_module(f"mobilerun.core.{package}")
    contract = getattr(module, base)
    assert contract is getattr(importlib.import_module(f"{module.__name__}.base"), base)
    assert contract is not getattr(mobilerun.core, domain)
    assert issubclass(contract, Extension)
    assert {base, *implementations} <= set(module.__all__)
    for name in implementations:
        assert issubclass(getattr(module, name), contract)


def test_framework_value_error_and_purchase_exports() -> None:
    from mobilerun.core import credentials, proxy
    from mobilerun.core.proxy.account import purchase_connect_proxy
    from mobilerun.errors.credentials import CredentialDeviceRequired
    from mobilerun.models.credentials import Credential

    assert {"Credential", "CredentialDeviceRequired"} <= set(credentials.__all__)
    assert credentials.Credential is Credential
    assert credentials.CredentialDeviceRequired is CredentialDeviceRequired
    assert "purchase_connect_proxy" in proxy.__all__
    assert proxy.purchase_connect_proxy is purchase_connect_proxy


def test_minimal_1x_extension_subclasses_compile_without_device() -> None:
    from datetime import datetime

    from mobilerun.core.credentials import CredentialProvider
    from mobilerun.core.extensions import compile_tools
    from mobilerun.core.mailbox import Mailbox

    class Vault(CredentialProvider):
        pass

    class Inbox(Mailbox):
        @property
        def address(self) -> str | None:
            return None

        async def wait_for_code(
            self,
            *,
            sender: str | None = None,
            timeout: float = 60,
            after: datetime | None = None,
        ) -> str:
            return "123456"

    assert [tool.name for tool in compile_tools([Vault()])] == ["vault.list"]
    assert not compile_tools([Inbox()])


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

    assert set(mobilerun.core.__all__) == set(CORE_EXPORTS) | set(CORE_ONLY_EXPORTS)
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
    for name in expected:
        parameters = inspect.signature(getattr(Workspace, name)).parameters
        assert not {"api_key", "base_url", "billing", "client"}.intersection(
            parameters
        ), name


@pytest.mark.parametrize("suffix", ["credential_manager"])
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
        ["device", "set-default"],
        ["device", "unset-default"],
        ["device", "setup"],
        ["device", "ping"],
        ["device", "input", "tap"],
    ],
)
def test_current_command_help(path):
    result = CliRunner().invoke(cli, [*path, "--help"])
    assert result.exit_code == 0, result.output


def test_1x_providers_do_not_warn_on_import_or_construction():
    run_python("""
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

warnings.simplefilter("error", DeprecationWarning)
with patch("mobilerun.clients.cloud.transport.client.cloud_client"):
    from mobilerun.core.credentials import CloudCredentials, CredentialProvider
    CloudCredentials()
from mobilerun.core.credentials import DictCredentials, EnvCredentials, FileCredentials
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun import CloudFixedProxy, CloudRotatingProxy, CloudSocks5Proxy

CredentialProvider()
with TemporaryDirectory() as folder:
    FileCredentials(Path(folder) / "empty.yml")
DictCredentials({})
EnvCredentials(prefix="TEST_EMPTY_VAULT_")
CloudMailbox("existing")
CloudPhoneNumber("existing")
CloudFixedProxy("existing")
CloudRotatingProxy("existing")
CloudSocks5Proxy("localhost", 1080)
""")
