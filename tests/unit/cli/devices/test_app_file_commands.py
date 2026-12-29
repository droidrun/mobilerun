"""App and file CLI contracts with a fake core connection owner."""

import importlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from inspect import signature
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AppIdentity,
    Device,
    FileEntry,
    InstalledApp,
)
from mobilerun_core.errors import AppOperationError

from mobilerun.cli.base import menu
from mobilerun.cli.devices import device
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.prompts import pickers, source
from mobilerun.clients.cloud.transport import client as cloud_client
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.core.workspace import Workspace
from mobilerun.models import App, WorkspaceFile
from tests.support.devices import FakeDriver, fake_device

_CORE_SCAN = "scan_media" in signature(Device.push_file).parameters
_WORKSPACE_SCAN = "scan_media" in signature(Workspace.push_file).parameters


@pytest.mark.parametrize(
    "group,verb,flag", [("app", "install", "--app-id"), ("file", "push", "--file-id")]
)
@pytest.mark.parametrize("interactive", [False, True])
def test_transfer_workspace_uses_device_base_url(
    driver, monkeypatch, group, verb, flag, interactive
):
    urls = []
    app = App(AppIdentity("org.example", 10, "1.0"), "Example", "asset")
    item = WorkspaceFile("asset", "image.png", "image/png", 3, datetime.now(UTC))

    class FakeWorkspace:
        def __init__(self, *, base_url=None):
            urls.append(base_url)

        async def list_apps(self):
            return [app]

        async def get_app(self, app_id):
            assert app_id == "asset"
            return app

        async def list_files(self):
            return [item]

        async def push_file(self, item, device, path, *, scan_media):
            assert item.id == "asset"

    module = importlib.import_module(f"mobilerun.cli.devices.{group}.{verb}")
    monkeypatch.setattr(module, "Workspace", FakeWorkspace)
    monkeypatch.setattr(source, "Workspace", FakeWorkspace)
    monkeypatch.setattr(source, "is_interactive", lambda: True)
    monkeypatch.setattr(
        source, "select_prompt_async", AsyncMock(side_effect=["workspace", "asset"])
    )
    args = [
        group,
        verb,
        "--device",
        "serial",
        "--cloud",
        "--yes",
        "--base-url",
        "https://staging.test",
    ]
    if not interactive:
        args.extend([flag, "asset"])
    result = CliRunner().invoke(device, args)
    assert result.exit_code == 0, repr(result.exception)
    assert urls == ["https://staging.test"] * (2 if interactive else 1)


@pytest.fixture
def driver(monkeypatch: pytest.MonkeyPatch) -> FakeDriver:
    fake = FakeDriver(
        device_id="serial", apps=[{"label": "Browser", "package": "com.browser"}]
    )

    class Factory:
        def __init__(self, **kwargs: Any) -> None:
            self.cloud = "client" in kwargs
            self.phone: Device | None = None

        async def get(self, target: str, **kwargs: Any) -> Device:
            fake.calls.append(("connect", (target,), {}))
            self.phone = fake_device(driver=fake)
            info = replace(
                self.phone.info(),
                backend=(
                    "cloud"
                    if self.cloud
                    else kwargs.get("backend") or "local-android-adb"
                ),
            )
            monkeypatch.setattr(self.phone, "info", lambda: info)

            # The caller-driver backend has no native install, list or delete
            # route. Stub their public facade methods.
            async def install(source: object, **options: Any) -> InstalledApp:
                fake.calls.append(("install_app", (source,), options))
                return InstalledApp(AppIdentity("org.example", 10, "1.0"), "Example")

            async def list_files(directory: str) -> list[FileEntry]:
                fake.calls.append(("list_files", (directory,), {}))
                return [FileEntry(f"{directory}/a.txt", "a.txt", 3, None, "file")]

            async def delete_file(path: str) -> None:
                fake.calls.append(("delete_file", (path,), {}))

            monkeypatch.setattr(self.phone, "install_app", install)
            monkeypatch.setattr(self.phone, "list_files", list_files)
            monkeypatch.setattr(self.phone, "delete_file", delete_file)
            if _CORE_SCAN:
                core_push = self.phone.push_file

                async def push_file(
                    source: bytes | str, path: str, *, scan_media: bool = False
                ) -> None:
                    # The fake caller driver has no Android scan route.
                    await core_push(source, path)
                    if scan_media:
                        fake.calls.append(("scan_media", (path,), {}))

                monkeypatch.setattr(self.phone, "push_file", push_file)
            original = self.phone.aclose

            async def close():
                await original()
                fake.calls.append(("close", (), {}))

            monkeypatch.setattr(self.phone, "aclose", close)
            return self.phone

    from mobilerun.cli.devices.utils.connection import device as routes

    monkeypatch.setattr(routes, "LocalDevices", Factory)
    monkeypatch.setattr(routes, "Devices", Factory)
    monkeypatch.setenv("MOBILERUN_API_KEY", "test")
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test"
    )
    return fake


@pytest.mark.parametrize(
    "args, call, stdout",
    [
        (
            ["start", "org.example"],
            ("start_app", ("org.example",), {"activity": None}),
            "✓ serial: Started org.example\n",
        ),
        (
            ["stop", "org.example"],
            ("stop_app", ("org.example",), {}),
            "✓ Stopped org.example on serial\n",
        ),
        (
            ["open", "example://open"],
            ("open_deep_link", ("example://open",), {"package": None, "action": None}),
            "✓ Opened example://open on serial\n",
        ),
    ],
    ids=["start", "stop", "open"],
)
def test_app_actions(
    driver: FakeDriver, args: list[str], call: tuple, stdout: str
) -> None:
    result = CliRunner().invoke(device, ["app", *args, "serial"])
    assert result.exit_code == 0, result.output
    assert result.stdout == stdout
    assert driver.calls == [("connect", ("serial",), {}), call, ("close", (), {})]


@pytest.mark.parametrize("machine", [False, True], ids=["plain", "json"])
def test_app_list_preserves_output(driver: FakeDriver, machine: bool) -> None:
    args = ["app", "list", "serial", "--system"]
    result = CliRunner().invoke(device, [*args, "--json"] if machine else args)
    assert result.exit_code == 0, result.output
    if machine:
        assert json.loads(result.stdout) == [
            {"label": "Browser", "app_id": "com.browser"}
        ]
    else:
        assert result.stdout == "Apps · 1\n\nBrowser    com.browser\n"
    assert driver.calls[1] == ("get_apps", (), {"include_system": True})


@pytest.mark.parametrize("workspace", [False, True], ids=["apk", "workspace"])
def test_install_forwards_source_and_flags(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, workspace: bool
) -> None:
    if workspace:
        lookup = AsyncMock(
            return_value=App(AppIdentity("org.example", 10, "1.0"), "Example", "asset")
        )
        monkeypatch.setattr(Workspace, "get_app", lookup)
        source: str | AppIdentity = AppIdentity("org.example", 10, "1.0")
        args = ["--app-id", "asset", "serial", "--cloud"]
    else:
        path = tmp_path / "a.apk"
        path.write_bytes(b"apk")
        source = str(path)
        args = [source, "serial", "--no-grant"]
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    result = CliRunner().invoke(
        device,
        ["app", "install", *args, "--reinstall", "--yes"],
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == "✓ serial: Installed org.example 1.0\n"
    assert result.stderr == "Installing on serial…\n"
    action, sources, options = driver.calls[1]
    assert (action, sources) == ("install_app", (source,))
    assert options["reinstall"] is True
    assert options["grant_permissions"] is workspace
    if workspace:
        lookup.assert_awaited_once_with("asset")


def test_install_cloud_apk_approved(driver, tmp_path):
    path = tmp_path / "app.apk"
    path.touch()
    result = CliRunner().invoke(
        device,
        ["app", "install", str(path), "serial", "--cloud", "--yes"],
    )
    calls = [call for call in driver.calls if call[0] == "install_app"]
    assert result.exit_code == 0, result.output
    assert len(calls) == 1 and calls[0][1] == (str(path),)


def test_install_cloud_apk_refuses_without_confirmation(driver, tmp_path):
    path = tmp_path / "app.apk"
    path.touch()
    result = CliRunner().invoke(
        device, ["app", "install", str(path), "serial", "--cloud"]
    )
    assert result.exit_code == 1
    assert "--yes" in result.stderr
    assert not [call for call in driver.calls if call[0] == "install_app"]


@pytest.mark.parametrize("machine", [False, True], ids=["plain", "json"])
def test_file_list_renders_entries(driver: FakeDriver, machine: bool) -> None:
    args = ["file", "list", "/files", "serial"]
    result = CliRunner().invoke(device, [*args, "--json"] if machine else args)
    assert result.exit_code == 0, result.output
    if machine:
        assert json.loads(result.stdout) == [
            {
                "path": "/files/a.txt",
                "name": "a.txt",
                "size_bytes": 3,
                "modified_at": None,
                "kind": "file",
            }
        ]
    else:
        assert result.stdout == "Files · 1\n\n/files/a.txt\n"
    assert driver.calls[1] == ("list_files", ("/files",), {})


@pytest.mark.parametrize(
    "name, flags, remote",
    [
        pytest.param(
            "a.png",
            [],
            "/sdcard/DCIM/Camera/a.png",
            marks=pytest.mark.xfail(
                not _CORE_SCAN,
                strict=True,
                reason="core push_file(scan_media=) landing",
            ),
        ),
        ("a.txt", [], "/sdcard/Download/a.txt"),
        ("a.txt", ["--dest", "/custom/"], "/custom/a.txt"),
    ],
)
def test_push_uses_legacy_destination(
    driver: FakeDriver, tmp_path: Path, name: str, flags: list[str], remote: str
) -> None:
    path = tmp_path / name
    path.write_bytes(b"\xff\x00")
    result = CliRunner().invoke(device, ["file", "push", str(path), *flags, "serial"])
    assert result.exit_code == 0, result.output
    assert result.stdout == f"{remote}\n"
    assert result.stderr == "Pushing to serial…\n"
    assert driver.calls[1] == ("push_file", (str(path), remote), {})
    assert driver.files[remote] == b"\xff\x00"
    assert driver.calls[2:-1] == (
        [("scan_media", (remote,), {})] if name == "a.png" else []
    )


@pytest.mark.parametrize(
    "cloud",
    [
        True,
        pytest.param(
            False,
        ),
    ],
    ids=["cloud", "local-adb"],
)
def test_push_workspace_file(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch, cloud: bool
) -> None:
    item = WorkspaceFile("asset", "image.png", "image/png", 3, datetime.now(UTC))
    monkeypatch.setattr(Workspace, "list_files", AsyncMock(return_value=[item]))
    client = AsyncMock()
    client.__aenter__.return_value = client
    response = AsyncMock()
    response.read.return_value = b"png"
    client.files.with_raw_response.contents.return_value = response
    monkeypatch.setattr(cloud_client, "cloud_client", lambda *args, **kwargs: client)
    result = CliRunner().invoke(
        device,
        [
            "file",
            "push",
            "--file-id",
            "asset",
            "serial",
            *(["--cloud"] if cloud else []),
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == "/sdcard/DCIM/Camera/image.png\n"
    assert driver.calls[1] == (
        "push_file",
        (b"png", "/sdcard/DCIM/Camera/image.png"),
        {},
    )
    assert driver.calls[2:-1] == (
        [] if cloud else [("scan_media", ("/sdcard/DCIM/Camera/image.png",), {})]
    )


def test_pull_writes_binary_to_local_directory(
    driver: FakeDriver, tmp_path: Path
) -> None:
    driver.files["/files/a.bin"] = b"\xff\x00"
    result = CliRunner().invoke(
        device, ["file", "pull", "/files/a.bin", str(tmp_path), "serial"]
    )
    assert result.exit_code == 0, result.output
    path = tmp_path / "a.bin"
    assert path.read_bytes() == b"\xff\x00"
    assert result.stdout == f"{path}\n"
    assert result.stderr == "Pulling from serial…\n"
    assert driver.calls[1] == ("pull_file", ("/files/a.bin",), {})


def test_push_prompts_for_source_after_connecting(driver, monkeypatch, tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"hello")
    monkeypatch.setattr(source, "is_interactive", lambda: True)

    async def choose(*args):
        assert driver.calls == [("connect", ("serial",), {})]
        return "local"

    monkeypatch.setattr(source, "select_prompt_async", choose)
    monkeypatch.setattr(source, "text_prompt_async", AsyncMock(return_value=str(path)))
    result = CliRunner().invoke(device, ["file", "push", "--device", "serial"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "/sdcard/Download/a.txt\n"
    assert driver.files["/sdcard/Download/a.txt"] == b"hello"


def test_unsupported_push_does_not_look_up_workspace_files(driver, monkeypatch):
    driver.supported.discard("push_file")
    lookup = AsyncMock(return_value=[])
    monkeypatch.setattr(Workspace, "list_files", lookup)

    result = CliRunner().invoke(
        device, ["file", "push", "--file-id", "asset", "serial"]
    )

    assert result.exit_code == 1
    assert result.stderr.startswith("Error: 'push_file' is not supported")
    lookup.assert_not_awaited()


@pytest.mark.parametrize(
    "group,verb,flag", [("app", "install", "--app-id"), ("file", "push", "--file-id")]
)
@pytest.mark.parametrize("conflict", [False, True], ids=["missing", "conflicting"])
def test_bad_transfer_source_never_opens_device(
    driver, tmp_path, group, verb, flag, conflict
):
    args = [group, verb, "--device", "serial"]
    if conflict:
        path = tmp_path / "input.apk"
        path.write_bytes(b"data")
        args.extend([str(path), flag, "workspace-id"])
    result = CliRunner().invoke(device, args)
    assert result.exit_code == 2, result.output
    assert ("not both" if conflict else "Provide a local path") in result.stderr
    assert driver.calls == []


@pytest.mark.parametrize("case", ["yes", "approve", "denied", "noninteractive"])
def test_rm_uses_cli_approval(
    driver: FakeDriver,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    interactive = case in {"approve", "denied"}
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)
    prompt = AsyncMock(return_value=case == "approve")
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    flags = ["--yes"] if case == "yes" else []
    operand = "/files/a.txt"
    result = CliRunner().invoke(device, ["file", "rm", operand, "serial", *flags])
    if interactive:
        prompt.assert_awaited_once_with("Approve device delete file?", default=False)
    else:
        prompt.assert_not_awaited()
    approved = case in {"yes", "approve"}
    assert result.exit_code == (0 if approved else 1), result.output
    assert result.stdout == (f"✓ Deleted {operand} from serial\n" if approved else "")
    assert driver.calls == [
        ("connect", ("serial",), {}),
        *([("delete_file", (operand,), {})] if approved else []),
        ("close", (), {}),
    ]
    if case == "noninteractive":
        assert "--yes" in result.stderr


def test_uninstall_failure_prints_package_manager_status(driver: FakeDriver) -> None:
    driver.failures["uninstall_app"] = AppOperationError(
        "App uninstall failed", reason="DELETE_FAILED_INTERNAL_ERROR"
    )
    result = CliRunner().invoke(
        device, ["app", "uninstall", "org.example", "serial", "--android", "--yes"]
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    assert (
        result.stderr == "Error: App uninstall failed: DELETE_FAILED_INTERNAL_ERROR\n"
    )


@pytest.mark.parametrize("case", ["yes", "approve", "denied", "noninteractive"])
def test_uninstall_uses_cli_approval(driver, monkeypatch, case):
    interactive = case in {"approve", "denied"}
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)
    prompt = AsyncMock(return_value=case == "approve")
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    flags = ["--yes"] if case == "yes" else []
    result = CliRunner().invoke(
        device, ["app", "uninstall", "org.example", "serial", *flags]
    )
    approved = case in {"yes", "approve"}
    assert result.exit_code == (0 if approved else 1), result.output
    assert driver.calls == [
        ("connect", ("serial",), {}),
        *([("uninstall_app", ("org.example",), {})] if approved else []),
        ("close", (), {}),
    ]
    if interactive:
        prompt.assert_awaited_once_with(
            "Approve device uninstall app (app data will be deleted)?", default=False
        )
    else:
        prompt.assert_not_awaited()
    if case == "noninteractive":
        assert "--yes" in result.stderr


def test_uninstall_picker_prompts_for_approval_after_choice(
    driver: FakeDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    pick = AsyncMock(return_value="com.browser")
    monkeypatch.setattr(pickers, "select_prompt_async", pick)

    async def confirm(*args, **kwargs):
        pick.assert_awaited_once()
        return True

    prompt = AsyncMock(side_effect=confirm)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    result = CliRunner().invoke(device, ["app", "uninstall", "--device", "serial"])
    assert result.exit_code == 0, result.output
    assert "✓ Uninstalled com.browser from serial" in result.stdout
    prompt.assert_awaited_once()
    assert driver.calls[1:3] == [
        ("get_apps", (), {"include_system": False}),
        ("uninstall_app", ("com.browser",), {}),
    ]


def test_stop_sanitizes_transport_error_and_closes(driver: FakeDriver) -> None:
    driver.failures["stop_app"] = RuntimeError("sensitive transport details")
    result = CliRunner().invoke(device, ["app", "stop", "org.example", "serial"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == "Error: stop_app request failed\n"
    assert "sensitive transport details" not in result.output
    assert driver.calls[1:] == [("stop_app", ("org.example",), {}), ("close", (), {})]


def test_open_prompts_for_url_after_connecting(driver, monkeypatch):
    async def prompt(_):
        assert driver.calls == [("connect", ("serial",), {})]
        return "example://open"

    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "text_prompt_async", prompt)
    result = CliRunner().invoke(device, ["app", "open", "--device", "serial"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "✓ Opened example://open on serial\n"


def test_noninteractive_install_refuses_without_yes(driver, tmp_path):
    path = tmp_path / "app.apk"
    path.write_bytes(b"apk")
    result = CliRunner().invoke(device, ["app", "install", str(path), "serial"])
    assert result.exit_code == 1, result.output
    assert "--yes" in result.stderr
    assert not any(call[0] == "install_app" for call in driver.calls)


def test_pull_reports_missing_phone_file(driver, monkeypatch, tmp_path):
    from async_adbutils.errors import AdbError

    monkeypatch.setattr(
        driver,
        "pull_file",
        AsyncMock(
            side_effect=AdbError(
                "open failed: No such file or directory", "/sdcard/nope.txt"
            )
        ),
    )
    result = CliRunner().invoke(
        device, ["file", "pull", "/sdcard/nope.txt", str(tmp_path), "serial"]
    )

    assert result.exit_code == 1
    assert result.stderr == (
        "Pulling from serial…\nError: File '/sdcard/nope.txt' does not exist on the phone.\n"
    )
    assert not (tmp_path / "nope.txt").exists()


def test_rm_reports_missing_phone_file(driver, monkeypatch):
    from mobilerun.cli.devices.utils.connection import device as routes

    connect = routes.LocalDevices.get

    async def open_with_missing_file(self, *args, **kwargs):
        phone = await connect(self, *args, **kwargs)
        monkeypatch.setattr(
            phone, "delete_file", AsyncMock(side_effect=FileNotFoundError())
        )
        return phone

    monkeypatch.setattr(routes.LocalDevices, "get", open_with_missing_file)
    result = CliRunner().invoke(
        device, ["file", "rm", "/sdcard/nope.txt", "serial", "--yes"]
    )

    assert result.exit_code == 1
    assert (
        result.stderr == "Error: File '/sdcard/nope.txt' does not exist on the phone.\n"
    )


def test_pull_keeps_unexpected_failure_generic(driver, monkeypatch, tmp_path):
    monkeypatch.setattr(
        driver,
        "pull_file",
        AsyncMock(side_effect=RuntimeError("open failed: No such file or directory")),
    )

    result = CliRunner().invoke(
        device, ["file", "pull", "/sdcard/file.txt", str(tmp_path), "serial"]
    )

    assert result.exit_code == 1
    assert result.stderr == (
        "Pulling from serial…\nError: unexpected failure (use --debug for details)\n"
    )
