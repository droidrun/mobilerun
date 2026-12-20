"""Cross-group CLI contracts through a fake core connection owner."""

import importlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import DeviceInfo

from mobilerun.cli.app import cli
from mobilerun.cli.base import menu
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.devices.base import device as device_base
from mobilerun.cli.devices.group import device
from mobilerun.cli.devices.utils.connection import device as connection
from mobilerun.cli.devices.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.migrations import CURRENT_VERSION
from mobilerun.config.user_config import MobileConfig
from mobilerun.models.results import ExecutionResult
from tests.support.devices import FakeDriver, fake_device
from tests.support.macro import write_macro

CLOUD_ID = "11111111-1111-1111-1111-111111111111"


@pytest.fixture
def core(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    driver = FakeDriver(apps=[{"package": "org.example", "label": "Example"}])
    local = SimpleNamespace(
        list_android_devices=AsyncMock(return_value=[]), ensure_portal_ready=AsyncMock()
    )
    closed = AsyncMock()

    class Factory:
        def __init__(
            self,
            *,
            client=None,
            hitl_gate: Callable[..., Awaitable[bool]],
            **kwargs: object,
        ) -> None:
            self.base_url = str(client.base_url).rstrip("/") if client else None
            self.phone = fake_device(driver=driver, hitl_gate=hitl_gate)
            self.local = local
            self.connect = AsyncMock(return_value=self.phone)
            owners.append(self)

            original = self.phone.aclose

            async def close():
                await original()
                await closed()

            monkeypatch.setattr(self.phone, "aclose", close)

        async def get(self, *args, **kwargs):
            return await self.connect(*args, **kwargs)

    owners = []
    monkeypatch.setattr(connection, "LocalDevices", Factory)
    monkeypatch.setattr(connection, "CloudDevices", Factory)
    monkeypatch.setattr("mobilerun.macro.cli.replay.LocalSetup", lambda **kwargs: local)
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "fake"
    )
    return SimpleNamespace(driver=driver, owners=owners, local=local, closed=closed)


@pytest.mark.parametrize(
    "path",
    [
        ["input", "tap", "1", "2"],
        ["screen", "ui"],
        ["app", "stop", "app.id"],
        ["settings", "language", "get"],
    ],
    ids=["input", "screen", "app", "settings"],
)
def test_conflicting_target_never_connects(
    core: SimpleNamespace, path: list[str]
) -> None:
    result = CliRunner().invoke(device, [*path, "first", "-d", "second"])
    assert result.exit_code == 2
    assert "refer to different devices" in result.output
    assert core.owners == []


@pytest.mark.parametrize(
    "suffix", [[], ["-h"], ["--help"]], ids=["bare", "short", "long"]
)
def test_clipboard_bare_and_help_never_connect(
    core: SimpleNamespace, suffix: list[str]
) -> None:
    result = CliRunner().invoke(cli, ["device", "input", "clipboard", *suffix])
    assert result.exit_code in {0, 2}
    assert {"get", "set"} <= set(result.output.split())
    assert core.owners == []


@pytest.mark.parametrize(
    "name",
    "install uninstall pull push files rm open location language timezone clipboard action actions call extensions".split(),
)
def test_branch_only_flat_paths_removed(name: str) -> None:
    result = CliRunner().invoke(device, [name, "--help"])
    assert result.exit_code == 2


@pytest.mark.parametrize(
    "name", ["app", "file", "input", "screen", "settings", "cloud"]
)
def test_group_packages_match_tree(name: str) -> None:
    module = importlib.import_module(f"mobilerun.cli.devices.{name}")
    assert module.__file__ is not None
    assert Path(module.__file__).name == "__init__.py"
    assert CliRunner().invoke(device, [name, "--help"]).exit_code == 0


def test_every_device_command_module_matches_its_path() -> None:
    def visit(group: click.Group, path: str) -> None:
        for name, command in group.commands.items():
            if command.hidden:
                continue
            expected = path + "." + name.replace("-", "_")
            assert command.callback is not None
            assert command.callback.__module__ == expected
            if isinstance(command, click.Group):
                module = importlib.import_module(expected)
                assert module.__file__ is not None
                assert Path(module.__file__).name == "__init__.py"
                visit(command, expected)

    visit(device, "mobilerun.cli.devices")


@pytest.mark.parametrize("operation", ["start", "stop", "uninstall"])
def test_installed_app_picker(
    core: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    seen: list[SelectChoice] = []

    async def pick(label: str, choices: list[SelectChoice]) -> str:
        seen.extend(choices)
        return "org.example"

    monkeypatch.setattr(pickers, "select_prompt_async", pick)
    args = ["app", operation, "-d", "serial"]
    if operation == "uninstall":
        args.append("--yes")
    result = CliRunner().invoke(device, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert seen[0].label == "Example"
    assert seen[-1].value == "__manual__"
    assert core.driver.calls == [
        ("get_apps", (), {"include_system": False}),
        (
            f"{operation}_app",
            ("org.example",),
            {"activity": None} if operation == "start" else {},
        ),
    ]
    core.closed.assert_awaited_once()


@pytest.mark.parametrize("flag", ["--device", "-d"])
def test_agent_run_device_option_reaches_runner(
    monkeypatch: pytest.MonkeyPatch, core: SimpleNamespace, flag: str
) -> None:
    pytest.importorskip("mobilerun_agents", reason="requires mobilerun-agents add-on")
    from mobilerun_agents.agent.action_selector.loader import SetupSpec
    from mobilerun_agents.config.user_config import MobileConfig as AgentConfig

    module = importlib.import_module("mobilerun_agents.cli.agent.run")
    do = AsyncMock(return_value=ExecutionResult(success=True, device="serial"))
    monkeypatch.setattr(module, "load_config", lambda path: AgentConfig())
    monkeypatch.setattr(module, "configure_cli_logging", lambda **kwargs: None)
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=SetupSpec()))
    monkeypatch.setattr(module.AgentOperator, "do", do)
    result = CliRunner().invoke(cli, ["agent", "run", "Open settings", flag, "serial"])
    assert result.exit_code == 0, (result.output, result.exception)
    (owner,) = core.owners
    owner.connect.assert_awaited_once_with(
        "serial", backend="local-android-adb", use_tcp=False, portal_mode="auto"
    )
    core.local.ensure_portal_ready.assert_not_awaited()
    do.assert_awaited_once_with(owner.phone, "Open settings", max_steps=None)
    core.closed.assert_awaited_once()


@pytest.mark.parametrize("flag", ["--device", "-d"])
def test_agent_replay_device_option_reaches_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str
) -> None:
    pytest.importorskip("mobilerun_agents", reason="requires mobilerun-agents add-on")
    from mobilerun_agents.config.user_config import MobileConfig as AgentConfig

    module = importlib.import_module("mobilerun_agents.cli.macro_agent.replay")
    monkeypatch.setattr(module, "load_config", AgentConfig)
    # This callback is synchronous; keep the async replay/LLM path uncalled.
    received: list[str | None] = []

    def intercept(operator: object, *, target: str | None, **kwargs: object) -> None:
        received.append(target)

    monkeypatch.setattr(module, "run_replay", intercept)
    path = write_macro(tmp_path)
    result = CliRunner().invoke(
        cli, ["macro-agent", "replay", str(path), flag, "serial"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert received == ["serial"]


def test_macro_dry_run_keeps_transport_flags_without_device(
    tmp_path: Path, core: SimpleNamespace
) -> None:
    path = write_macro(tmp_path)
    result = CliRunner().invoke(
        cli, ["macro", "replay", str(path), "--dry-run", "--android", "--tcp"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert core.owners == []


def test_device_help_lists_lifecycle_and_action_groups() -> None:
    result = CliRunner().invoke(device, ["--help"])
    assert result.exit_code == 0
    words = set(result.output.split())
    assert (
        set(
            "list connect disconnect ping setup input app screen file settings cloud".split()
        )
        <= words
    )


def test_device_rejects_exclusive_flags(core: SimpleNamespace) -> None:
    result = CliRunner().invoke(
        device, ["input", "tap", "1", "1", "target", "--android", "--ios"]
    )
    assert result.exit_code == 2
    assert "Choose at most one device type flag" in result.output
    assert core.owners == []


def test_tap_passes_adb_transport_from_config(
    core: SimpleNamespace, tmp_path: Path
) -> None:
    config = tmp_path / "device.yaml"
    config.write_text(
        f"_version: {CURRENT_VERSION}\ndevice:\n  use_tcp: true\n  platform: ios\n"
        "  auth_token: example\n  portal_mode: disabled\n  auto_setup: false\n"
    )
    result = CliRunner().invoke(
        device,
        [
            "input",
            "tap",
            "1",
            "2",
            "serial",
            "--config",
            str(config),
            "--android",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    (owner,) = core.owners
    owner.connect.assert_awaited_once_with(
        "serial", backend="local-android-adb", use_tcp=True, portal_mode="disabled"
    )
    core.local.ensure_portal_ready.assert_not_awaited()


def test_tap_loads_default_config_and_uses_tcp(
    monkeypatch: pytest.MonkeyPatch, core: SimpleNamespace
) -> None:
    config = MobileConfig()
    config.device.use_tcp = True
    paths: list[str | None] = []

    def load_default(path: str | None) -> MobileConfig:
        paths.append(path)
        return config

    monkeypatch.setattr(ConfigLoader, "load", load_default)
    result = CliRunner().invoke(
        device, ["input", "tap", "1", "2", "serial", "--android"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert paths == [None]
    (owner,) = core.owners
    owner.connect.assert_awaited_once_with(
        "serial", backend="local-android-adb", use_tcp=True, portal_mode="auto"
    )
    core.local.ensure_portal_ready.assert_not_awaited()


@pytest.mark.parametrize("platform", ["ios", "android"])
def test_tap_passes_portal_url_and_platform_token(
    core: SimpleNamespace, tmp_path: Path, platform: str
) -> None:
    config = tmp_path / "device.yaml"
    config.write_text(
        f"_version: {CURRENT_VERSION}\ndevice:\n  platform: {platform}\n  auth_token: test-token\n"
    )
    result = CliRunner().invoke(
        device,
        [
            "input",
            "tap",
            "1",
            "2",
            "http://phone",
            "--config",
            str(config),
            f"--{platform}",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    (owner,) = core.owners
    owner.connect.assert_awaited_once_with(
        backend=f"local-{platform}-http", id="http://phone", token="test-token"
    )
    core.local.ensure_portal_ready.assert_not_awaited()


@pytest.mark.parametrize("backend", ["cloud", "visual-remote"])
def test_tap_forwards_cloud_and_visual_remote_connection_options(
    core: SimpleNamespace, tmp_path: Path, backend: str
) -> None:
    if backend == "cloud":
        args = [CLOUD_ID, "--base-url", "https://cloud.test"]
    else:
        config = tmp_path / "device.yaml"
        config.write_text(
            f"_version: {CURRENT_VERSION}\ndevice:\n  device_id: remote-id\n"
        )
        args = ["http://remote", "--remote", "--config", str(config)]
    result = CliRunner().invoke(device, ["input", "tap", "1", "2", *args])
    assert result.exit_code == 0, (result.output, result.exception)
    (owner,) = core.owners
    if backend == "cloud":
        assert owner.base_url == "https://cloud.test"
        owner.connect.assert_awaited_once_with(CLOUD_ID)
    else:
        owner.connect.assert_awaited_once_with(
            "remote-id", backend="visual-remote", url="http://remote"
        )


def test_autoselection_ignores_obsolete_device_environment_variable(
    monkeypatch: pytest.MonkeyPatch, core: SimpleNamespace
) -> None:
    monkeypatch.setattr(
        connection,
        "discover_devices",
        AsyncMock(
            return_value=[DeviceInfo("emulator", "local-android-adb", state="device")]
        ),
    )
    monkeypatch.setenv("MOBILERUN_DEFAULT_DEVICE", "obsolete")
    monkeypatch.setattr(device_base, "is_interactive", lambda: True)
    result = CliRunner().invoke(device, ["input", "tap", "1", "2"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Using emulator" in result.stderr
    (owner,) = core.owners
    assert owner.connect.await_args.args == ("emulator",)


def test_missing_device_noninteractive_errors_before_discovery(
    core: SimpleNamespace,
) -> None:
    result = CliRunner().invoke(device, ["input", "tap", "1", "2"])
    assert result.exit_code == 2, result.output
    assert "Pass DEVICE or --device" in result.stderr
    assert core.owners == []


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("serial", "android"),
        ("192.168.1.20:5555", "android"),
        ("emulator-5554", "android"),
        ("123e4567-e89b-12d3-a456-426614174000", "cloud"),
        ("http://127.0.0.1:8000", "http"),
        ("HTTPS://example.test:8000", "http"),
    ],
)
def test_classify_target(target: str, expected: str) -> None:
    from mobilerun.cli.devices.utils.targets import classify_target

    assert classify_target(target) == expected


def test_display_label_without_device_id() -> None:
    from mobilerun.cli.devices.utils.labels import display_label

    assert display_label(None) == "unknown device"


def test_visual_remote_url_without_id(core):
    result = CliRunner().invoke(
        device, ["input", "tap", "1", "2", "http://remote", "--remote"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    (owner,) = core.owners
    owner.connect.assert_awaited_once_with("http://remote", backend="visual-remote")
