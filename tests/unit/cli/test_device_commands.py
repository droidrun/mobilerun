"""Cross-group CLI contracts through a fake core connection owner."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from mobilerun.cli.app import cli
from mobilerun.cli.base import menu
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.group import device
from mobilerun.cli.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.migrations import CURRENT_VERSION
from mobilerun.config.user_config import MobileConfig
from mobilerun.models.cli import SelectChoice
from tests.support.devices import FakeDriver, fake_device

CLOUD_ID = "11111111-1111-1111-1111-111111111111"


@pytest.fixture
def core(no_cloud_login, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    driver = FakeDriver(apps=[{"package": "org.example", "label": "Example"}])
    local = SimpleNamespace(list_android_devices=AsyncMock(return_value=[]))
    local_setup = SimpleNamespace(ensure_portal_ready=AsyncMock())
    closed = AsyncMock()

    class Factory:
        def __init__(
            self,
            *,
            base_url: str,
            **kwargs: object,
        ) -> None:
            self.base_url = base_url
            self.phone = fake_device(driver=driver)
            self.local = local
            self.local_setup = local_setup
            self.connect = AsyncMock(return_value=self.phone)
            owners.append(self)

        async def __aenter__(self) -> "Factory":
            return self

        async def __aexit__(self, *exc: object) -> None:
            await self.phone.aclose()
            await closed()

    owners: list[Factory] = []
    monkeypatch.setattr(selection, "AsyncMobilerun", Factory)
    monkeypatch.setattr(cloud_transport, "CoreMobilerun", Factory)
    return SimpleNamespace(
        driver=driver, owners=owners, local_setup=local_setup, closed=closed
    )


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
    core.local_setup.ensure_portal_ready.assert_not_awaited()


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
    core.local_setup.ensure_portal_ready.assert_not_awaited()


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
        backend=f"local-{platform}-http", url="http://phone", token="test-token"
    )
    core.local_setup.ensure_portal_ready.assert_not_awaited()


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
        owner.connect.assert_awaited_once_with(CLOUD_ID, backend=None)
    else:
        owner.connect.assert_awaited_once_with(
            "remote-id", backend="visual-remote", url="http://remote"
        )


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
    from mobilerun.cli.utils.targets import classify_target

    assert classify_target(target) == expected
