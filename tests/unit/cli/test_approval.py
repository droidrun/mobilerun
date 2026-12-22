"""Approval stays at the CLI boundary before device and local setup writes."""

import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AppIdentity,
    DiagnosticResult,
    InstalledApp,
    LocalSetup,
    ProxyStatus,
    SetupResult,
)

from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import device as device_base
from mobilerun.cli.devices.utils import approval
from tests.support.doctor import checks as checks

PHONE = "818c5ba1-e22a-4cc8-8408-aeef33d443cf"
ADDRESS = "localhost:5555"


@pytest.fixture
def operations(monkeypatch, tmp_path):
    device = SimpleNamespace(
        id=PHONE,
        info=lambda: SimpleNamespace(backend="local-android-adb"),
        aclose=AsyncMock(),
        proxy_status=AsyncMock(return_value=ProxyStatus(True, "socks5", "proxy")),
    )
    reboot = AsyncMock()
    client = SimpleNamespace(
        with_options=lambda **kwargs: SimpleNamespace(
            devices=SimpleNamespace(reboot=reboot)
        ),
    )

    @asynccontextmanager
    async def open_client(**kwargs):
        yield client if kwargs["cloud"] else None

    monkeypatch.setattr(device_base, "open_client", open_client)
    monkeypatch.setattr(device_base, "connect_device", AsyncMock(return_value=device))
    setup = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(setup, "adb_missing", lambda: False)
    set_default = importlib.import_module("mobilerun.cli.devices.set_default")
    unset_default = importlib.import_module("mobilerun.cli.devices.unset_default")
    monkeypatch.setattr(set_default, "discover_devices", AsyncMock(return_value=[]))
    save = Mock()
    monkeypatch.setattr(set_default, "save_default_device", save)
    monkeypatch.setattr(unset_default, "save_default_device", save)

    mutations = {"device.reboot": reboot}
    for action, result in {
        "install_app": InstalledApp(AppIdentity("example.app"), "Example"),
        "uninstall_app": None,
        "delete_file": None,
        "set_location": None,
        "reset_location": None,
        "set_timezone": None,
        "set_locale": None,
        "set_proxy": None,
    }.items():
        write = AsyncMock(return_value=result)
        setattr(device, action, write)
        mutations[f"device.{action}"] = write
    for action in ("setup_portal", "connect_android", "disconnect_android"):
        write = AsyncMock(return_value=SetupResult(True, ADDRESS, action))
        monkeypatch.setattr(LocalSetup, action, write)
        mutations[f"local.{action}"] = write

    apk = tmp_path / "example.apk"
    apk.touch()
    return SimpleNamespace(mutations=mutations, apk=str(apk), save=save)


COMMANDS = [
    pytest.param(
        "device.install_app",
        ["device", "app", "install", "{apk}", "serial", "--android"],
        id="app-install",
    ),
    pytest.param(
        "device.uninstall_app",
        ["device", "app", "uninstall", "example.app", "serial"],
        id="app-uninstall",
    ),
    pytest.param(
        "device.delete_file",
        ["device", "file", "rm", "/sdcard/example", "serial"],
        id="file-rm",
    ),
    pytest.param(
        "device.set_location",
        ["device", "settings", "location", "set", "52.5", "13.4", "serial"],
        id="location-set",
    ),
    pytest.param(
        "device.reset_location",
        ["device", "settings", "location", "reset", "serial"],
        id="location-reset",
    ),
    pytest.param(
        "device.set_timezone",
        ["device", "settings", "timezone", "set", "Europe/Berlin", "serial"],
        id="timezone-set",
    ),
    pytest.param(
        "device.set_locale",
        ["device", "settings", "language", "set", "de-DE", "serial"],
        id="language-set",
    ),
    pytest.param(
        "device.set_proxy", ["proxy", "bind", "proxy", PHONE], id="proxy-bind"
    ),
    pytest.param("local.setup_portal", ["device", "setup", "serial"], id="setup"),
    pytest.param(
        "local.connect_android", ["device", "set-default", ADDRESS], id="set-default"
    ),
    pytest.param(
        "local.disconnect_android",
        ["device", "unset-default", ADDRESS],
        id="unset-default",
    ),
]


@pytest.mark.parametrize("action,args", COMMANDS)
def test_device_mutation_requires_approval(monkeypatch, operations, action, args):
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    args = [arg.format(apk=operations.apk) for arg in args]
    runner = CliRunner()

    result = runner.invoke(cli, args)
    label = action.replace(".", " ").replace("_", " ")
    assert result.exit_code == 1, (result.output, result.exception)
    assert (
        result.stderr.splitlines()[-1]
        == f"Error: {label} requires interactive approval; pass --yes"
    )
    for write in operations.mutations.values():
        write.assert_not_awaited()
    operations.save.assert_not_called()

    result = runner.invoke(cli, [*args, "--yes"])
    assert result.exit_code == 0, (result.output, result.exception)
    for name, write in operations.mutations.items():
        assert write.await_count == int(name == action)
    prompt.assert_not_awaited()


@pytest.mark.parametrize(
    "action,args,message",
    [
        (
            "device.uninstall_app",
            ["device", "app", "uninstall", "example.app", "serial"],
            "Approve device uninstall app (app data will be deleted)?",
        ),
        (
            "local.setup_portal",
            ["device", "setup", "serial"],
            "Approve local setup portal?",
        ),
        (
            "device.reboot",
            ["device", "cloud", "reboot", PHONE],
            "Approve device reboot?",
        ),
    ],
    ids=["device", "local-setup", "cloud"],
)
def test_declined_approval_prevents_mutation(
    monkeypatch, operations, action, args, message
):
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)

    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1, (result.output, result.exception)
    assert result.stderr == "Error: not approved\n"
    prompt.assert_awaited_once_with(message, default=False)
    operations.mutations[action].assert_not_awaited()


@pytest.mark.parametrize(
    "repair,action",
    [
        ("install", "local.setup_portal"),
        ("update", "local.setup_portal"),
        ("accessibility", "local.enable_portal_accessibility"),
        ("tcp", "local.diagnose_android"),
    ],
)
def test_doctor_repair_requires_approval(monkeypatch, checks, repair, action):
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)

    if repair == "install":
        checks.normal["Portal Installed"] = DiagnosticResult(
            "Portal Installed", "fail", {"installed": False}
        )

        async def install(serial, **kwargs):
            checks.normal["Portal Installed"] = DiagnosticResult(
                "Portal Installed", "pass", {"installed": True}
            )
            return SetupResult(True, serial, "setup_portal")

        checks.setup.side_effect = install
    elif repair == "update":
        checks.release.side_effect = None
        checks.release.return_value = None
        checks.normal["Portal Version"] = DiagnosticResult(
            "Portal Version",
            "warn",
            {"installed": "0.7.0", "compatible": "0.7.1", "mapping_fetched": True},
        )
    elif repair == "accessibility":
        checks.normal["Accessibility"] = DiagnosticResult(
            "Accessibility", "fail", {"enabled": False}
        )

    args = ["doctor", "serial", "--fix"]
    runner = CliRunner()
    result = runner.invoke(cli, args)
    label = action.replace(".", " ").replace("_", " ")
    assert result.exit_code == 1, (result.output, result.exception)
    assert (
        result.stderr.splitlines()[-1]
        == f"Error: {label} requires interactive approval; pass --yes"
    )
    checks.setup.assert_not_awaited()
    checks.accessibility.assert_not_awaited()
    assert not any(
        call.kwargs["allow_changes"] for call in checks.diagnostic.await_args_list
    )

    result = runner.invoke(cli, [*args, "--yes"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert checks.setup.await_count == int(repair in {"install", "update"})
    if repair == "update":
        assert checks.setup.await_args.kwargs["uninstall"] is False
    assert checks.accessibility.await_count == int(repair == "accessibility")
    assert (
        sum(call.kwargs["allow_changes"] for call in checks.diagnostic.await_args_list)
        == 1
    )
    prompt.assert_not_awaited()
