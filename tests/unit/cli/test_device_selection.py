"""Discovery and transport selection through Click and a fake core owner."""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AsyncMobilerun,
    DeviceDescriptor,
    DeviceDisconnectedError,
    UnsupportedOperation,
)
from mobilerun_core.errors import CloudCredentialsRequired

from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.group import device
from mobilerun.cli.utils.connection import discovery
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.user_config import MobileConfig
from tests.support.devices import FakeDriver, fake_device


@pytest.fixture
def core(monkeypatch):
    driver = FakeDriver()
    adb = AsyncMock(
        return_value=[
            DeviceDescriptor("usb", "local-android-adb", "android", state="device")
        ]
    )
    cloud = AsyncMock(return_value=[])
    connect = AsyncMock(return_value=fake_device(driver=driver))
    inventory = AsyncMock(side_effect=AssertionError("unexpected picker inventory"))

    class Factory:
        def __init__(self, **kwargs):
            self.local = SimpleNamespace(list_android_devices=adb)
            self.connect = connect
            self.devices = SimpleNamespace(list=inventory, list_cloud=cloud)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(selection, "AsyncMobilerun", Factory)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", Factory)
    return SimpleNamespace(
        adb=adb,
        cloud=cloud,
        connect=connect,
        driver=driver,
        inventory=inventory,
    )


def test_discovery_local_and_cloud(monkeypatch, core):
    core.cloud.return_value = [
        DeviceDescriptor("cloud-1", "cloud", "android", "Phone", "stopped", "android")
    ]
    monkeypatch.setenv("MOBILERUN_API_KEY", "fake-key")
    devices = asyncio.run(discovery.discover_devices())
    assert [(d.id, d.backend, d.ready) for d in devices] == [
        ("usb", "local-android-adb", True),
        ("cloud-1", "cloud", False),
    ]

    result = CliRunner().invoke(device, ["list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [
        {"id": "usb", "source": "local", "default": False, "state": "device"},
        {
            "id": "cloud-1",
            "source": "cloud",
            "default": False,
            "name": "Phone",
            "state": "stopped",
            "type": "android",
        },
    ]


def test_missing_key_skips_cloud(core, capsys):
    core.cloud.side_effect = CloudCredentialsRequired()
    assert asyncio.run(discovery.discover_devices(local=False)) == []
    assert capsys.readouterr().err == ""


def test_cloud_error_warns_and_returns_local(monkeypatch, capsys, core):
    core.cloud.side_effect = RuntimeError("private upstream detail")
    monkeypatch.setenv("MOBILERUN_API_KEY", "fake-key")
    assert [d.id for d in asyncio.run(discovery.discover_devices())] == ["usb"]
    output = capsys.readouterr().err
    assert (
        "offline or unavailable" in output and "private upstream detail" not in output
    )


def test_cloud_discovery_debug_log_omits_http_query(monkeypatch, caplog, capsys, core):
    secret = "synthetic-private-inventory-value"
    request = httpx.Request("GET", "https://example.invalid/", params={"key": secret})
    response = httpx.Response(503, request=request)
    with pytest.raises(httpx.HTTPStatusError) as error:
        response.raise_for_status()
    core.cloud.side_effect = error.value
    monkeypatch.setenv("MOBILERUN_API_KEY", "fake-key")
    monkeypatch.setattr(logging.getLogger("mobilerun"), "propagate", True)

    with caplog.at_level(logging.DEBUG, logger=discovery.__name__):
        assert [d.id for d in asyncio.run(discovery.discover_devices())] == ["usb"]

    assert "Cloud discovery fail" in caplog.text
    assert secret not in caplog.text
    assert secret not in capsys.readouterr().err


def test_core_session_uses_saved_login_and_settings_base_url(monkeypatch):
    monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", "https://configured.example")
    LoginStore.from_settings().save({"api_key": "fake-saved-key"})

    async def check():
        async with cloud_transport.core_session() as run:
            assert run.client.api_key == "fake-saved-key"
            assert str(run.client.base_url).rstrip("/") == "https://configured.example"

    asyncio.run(check())


def test_cloud_list_errors_are_fatal(monkeypatch, core):
    monkeypatch.setenv("MOBILERUN_API_KEY", "fake-key")
    core.cloud.side_effect = RuntimeError("private upstream detail")
    result = CliRunner().invoke(device, ["list", "--cloud"])
    assert result.exit_code == 1
    assert "Error listing cloud devices: offline" in result.stderr
    assert "private upstream detail" not in result.stderr


@pytest.mark.parametrize("args", [[], ["--json"], ["--cloud"]])
def test_bad_login_does_not_hide_local_state(core, tmp_path, monkeypatch, args):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = LoginStore.from_settings().path
    path.parent.mkdir()
    path.write_text("{")
    sdk = AsyncMock(side_effect=AssertionError("invalid login must not open the SDK"))
    monkeypatch.setattr("mobilerun_sdk.AsyncMobilerun", sdk)

    async def resolve_login():
        async with AsyncMobilerun() as run:
            _ = run.client
        pytest.fail("invalid login did not stop cloud discovery")

    core.cloud.side_effect = resolve_login
    result = CliRunner().invoke(device, ["list", *args])
    assert "credentials" in result.stderr.lower()
    if "--cloud" in args:
        assert result.exit_code == 1
    elif "--json" in args:
        assert result.exit_code == 0
        assert json.loads(result.stdout)[0]["state"] == "device"
    else:
        assert result.exit_code == 0 and "usb" in result.stdout
    assert core.adb.await_count == (0 if "--cloud" in args else 1)
    sdk.assert_not_called()


def test_list_marks_saved_default(core):
    config = MobileConfig()
    config.device.serial = "usb"
    ConfigLoader.save(config)
    runner = CliRunner()
    result = runner.invoke(device, ["list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)[0]["default"] is True
    result = runner.invoke(device, ["list"])
    assert "★" in result.stdout and "usb" in result.stdout


@pytest.mark.parametrize("source", ["saved", "ANDROID_SERIAL"])
def test_unavailable_selected_target_does_not_fall_back(core, source, monkeypatch):
    if source == "saved":
        config = MobileConfig()
        config.device.serial = "missing"
        ConfigLoader.save(config)
    else:
        monkeypatch.setenv("ANDROID_SERIAL", "missing")
    core.connect.side_effect = DeviceDisconnectedError("private transport details")

    result = CliRunner().invoke(device, ["input", "tap", "1", "2"])

    assert result.exit_code == 1, result.output
    assert "Device disconnected." in result.stderr
    assert "private transport details" not in result.stderr
    assert core.connect.await_args.args == ("missing",)
    core.inventory.assert_not_awaited()


def test_unsupported_operation_renders_cleanly(core):
    core.driver.failures["tap"] = UnsupportedOperation(
        verb="tap", backend="demo", reason="no input"
    )
    result = CliRunner().invoke(device, ["input", "tap", "1", "2", "usb"])
    assert result.exit_code == 1
    assert "is not supported" in result.stderr


@pytest.mark.parametrize("platform,saved", [("ios", "android"), ("android", "ios")])
def test_portal_does_not_receive_other_platform_token(core, platform, saved):
    cfg = MobileConfig()
    cfg.device.platform = saved
    cfg.device.auth_token = "other-platform-test-token"
    ConfigLoader.save(cfg)
    result = CliRunner().invoke(
        device, ["input", "tap", "1", "2", f"--{platform}", "http://portal"]
    )
    assert result.exit_code == 0, result.output
    core.connect.assert_awaited_once_with(
        backend=f"local-{platform}-http", url="http://portal", token=None
    )
