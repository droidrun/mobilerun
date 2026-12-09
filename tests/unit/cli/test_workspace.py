"""Workspace resources and device file and app commands."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from mobilerun_core import AppIdentity, InstalledApp

import mobilerun.cli.workspace as group
from mobilerun.cli.app import cli
from mobilerun.cli.devices import device
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.prompts import source
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.core.workspace import Workspace
from mobilerun.models import App, WorkspaceFile
from tests.support.devices import FakeDriver, fake_device


def test_workspace_current_table_and_json(monkeypatch):
    from mobilerun.models import WorkspaceInfo

    info = WorkspaceInfo(
        owner_id="owner-1", user_id="user-1", auth_method="api_key", api_key_id="key-1"
    )
    monkeypatch.setattr(Workspace, "info", AsyncMock(return_value=info))
    runner = CliRunner()
    result = runner.invoke(cli, ["workspace", "current"])
    assert result.exit_code == 0, result.output
    assert "owner-1" in result.output and "user-1" in result.output
    result = runner.invoke(cli, ["workspace", "current", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["owner_id"] == "owner-1"


def test_account_status_shows_workspace_for_api_key(monkeypatch):
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setenv("MOBILERUN_API_KEY", "fake-api-key-9876")
    monkeypatch.setattr(
        Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner-1",
                user_id="user-1",
                auth_method="api_key",
                api_key_id="key-1",
            )
        ),
    )
    result = CliRunner().invoke(cli, ["account", "status"])
    assert result.exit_code == 0, result.output
    assert "owner-1" in result.output and "environment" in result.output
    assert "fake-api-key-9876" not in result.output
    assert "fak…9876" not in result.output
    assert "fake-api-key-9876" not in result.output


def test_workspace_current_requires_login(monkeypatch):
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(LoginStore, "load", lambda self: None)
    result = CliRunner().invoke(cli, ["workspace", "current"])
    assert result.exit_code != 0
    assert "Not logged in (run `mobilerun account login`)" in result.output


@pytest.fixture
def core_owner(monkeypatch):
    connect = AsyncMock(side_effect=AssertionError("unexpected device connection"))

    @asynccontextmanager
    async def owner(*, hitl_gate, **kwargs):
        phones = []

        async def attach(*args, **kwargs):
            phone = await connect(hitl_gate, *args, **kwargs)
            phones.append(phone)
            return phone

        try:
            yield SimpleNamespace(connect=attach)
        finally:
            for phone in phones:
                await phone.aclose()

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test"
    )
    return connect


@pytest.mark.parametrize("subgroup", ["files", "apps"])
def test_workspace_cli_upload(monkeypatch, tmp_path, subgroup):
    method = "upload_file" if subgroup == "files" else "upload_app"
    upload = AsyncMock(
        return_value=SimpleNamespace(
            id="file",
            resource_id="app",
            name="Upload",
            identity=AppIdentity("org.example"),
        )
    )
    monkeypatch.setattr(group.Workspace, method, upload)
    path = tmp_path / "app.apk"
    path.touch()
    args = ["workspace", subgroup, "upload", str(path), "--yes"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    upload.assert_awaited_once_with(str(path))


def test_workspace_cli_upload_list_and_delete_safety(monkeypatch, tmp_path):
    item = WorkspaceFile("f1", "a.png", "image/png", 3, datetime.now(timezone.utc))
    monkeypatch.setattr(group.Workspace, "upload_file", AsyncMock(return_value=item))
    monkeypatch.setattr(group.Workspace, "list_files", AsyncMock(return_value=[item]))
    monkeypatch.setattr(group.Workspace, "delete_file", AsyncMock())
    path = tmp_path / "a.png"
    path.write_bytes(b"png")
    runner = CliRunner()
    result = runner.invoke(cli, ["workspace", "files", "upload", str(path), "--yes"])
    assert result.exit_code == 0, result.output
    assert "f1" in result.output
    result = runner.invoke(cli, ["workspace", "files", "list", "--json"])
    assert result.exit_code == 0 and '"f1"' in result.output
    result = runner.invoke(cli, ["workspace", "files", "remove", "f1"])
    assert result.exit_code != 0
    group.Workspace.delete_file.assert_not_awaited()
    result = runner.invoke(cli, ["workspace", "files", "remove", "f1", "--yes"])
    assert result.exit_code == 0, result.output
    group.Workspace.delete_file.assert_awaited_once()


def test_workspace_groups_and_old_commands_removed():
    runner = CliRunner()
    for args in (
        ["workspace", "--help"],
        ["workspace", "files", "--help"],
        ["workspace", "apps", "--help"],
    ):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
    assert runner.invoke(cli, ["files", "--help"]).exit_code != 0
    assert runner.invoke(cli, ["device", "upload", "--help"]).exit_code != 0


def test_workspace_app_operations_and_removed_commands(monkeypatch, tmp_path):

    app = App(AppIdentity("org.example", version_name="1"), "Example", "app1")
    monkeypatch.setattr(group.Workspace, "list_apps", AsyncMock(return_value=[app]))
    monkeypatch.setattr(group.Workspace, "upload_app", AsyncMock(return_value=app))
    monkeypatch.setattr(group.Workspace, "delete_app", AsyncMock())
    path = tmp_path / "test.apk"
    path.write_bytes(b"apk")
    runner = CliRunner()
    for args in (
        ["list", "--json"],
        ["upload", str(path), "--yes"],
    ):
        result = runner.invoke(cli, ["workspace", "apps", *args])
        assert result.exit_code == 0, result.output
    assert (
        '"app1"' in runner.invoke(cli, ["workspace", "apps", "list", "--json"]).output
    )
    assert runner.invoke(cli, ["workspace", "apps", "remove", "app1"]).exit_code != 0
    group.Workspace.delete_app.assert_not_awaited()
    assert (
        runner.invoke(cli, ["workspace", "apps", "remove", "app1", "--yes"]).exit_code
        == 0
    )
    group.Workspace.delete_app.assert_awaited_once_with("app1")
    for group_name, command in (
        ("files", "push"),
        ("files", "download"),
        ("apps", "install"),
        ("apps", "show"),
        ("apps", "delete"),
    ):
        assert runner.invoke(cli, ["workspace", group_name, command]).exit_code != 0


def test_device_source_exclusive(tmp_path, core_owner):
    core_owner.side_effect = lambda *args, **kwargs: fake_device()
    apk = tmp_path / "file.apk"
    apk.write_bytes(b"data")
    runner = CliRunner()
    for command, flag in (("install", "--app-id"), ("push", "--file-id")):
        result = runner.invoke(
            cli,
            [
                "device",
                "app" if command == "install" else "file",
                command,
                str(apk),
                "serial",
                flag,
                "id",
                "--android",
            ],
        )
        assert result.exit_code == 2, result.output
        assert "either a local path" in result.output


def test_workspace_picker_uses_free_lists(monkeypatch):

    monkeypatch.setattr(source, "is_interactive", lambda: True)
    monkeypatch.setattr(
        source.Workspace,
        "list_apps",
        AsyncMock(
            return_value=[App(AppIdentity("pkg", version_name="1"), "Name", "a")]
        ),
    )
    answers = iter(["workspace", "a"])
    monkeypatch.setattr(source, "select_prompt_async", AsyncMock(side_effect=answers))
    assert asyncio.run(source.select_source_async(None, None, apps=True)) == (None, "a")
    source.Workspace.list_apps.assert_awaited_once()


def test_install_passes_options_and_closes_device(monkeypatch, tmp_path, core_owner):
    apk = tmp_path / "example.apk"
    apk.write_bytes(b"apk")
    close = AsyncMock()
    write = AsyncMock(
        return_value=InstalledApp(AppIdentity("org.example", 1, "1.0"), "Example")
    )

    async def connect(gate, *args, **kwargs):
        phone = fake_device()
        close.side_effect = phone.aclose
        monkeypatch.setattr(phone, "aclose", close)

        async def install(source, **options):
            assert await gate(
                "device.install_app",
                {"device_id": phone.device_id, "source": source, **options},
            )
            return await write(source, **options)

        monkeypatch.setattr(phone, "install_app", install)
        return phone

    core_owner.side_effect = connect
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    result = CliRunner().invoke(
        device,
        [
            "app",
            "install",
            str(apk),
            "serial",
            "--android",
            "--reinstall",
            "--no-grant",
            "--yes",
        ],
    )
    close.assert_awaited_once_with()
    assert result.exit_code == 0, result.output
    write.assert_awaited_once_with(str(apk), reinstall=True, grant_permissions=False)
    assert "org.example 1.0" in result.output


def test_uninstall_closes_device_even_on_failure(monkeypatch, core_owner):
    driver = FakeDriver(failures={"uninstall_app": RuntimeError("private detail")})
    close = AsyncMock()

    async def connect(gate, *args, **kwargs):
        phone = fake_device(driver=driver, hitl_gate=gate)
        close.side_effect = phone.aclose
        monkeypatch.setattr(phone, "aclose", close)
        return phone

    core_owner.side_effect = connect
    result = CliRunner().invoke(
        device, ["app", "uninstall", "example.app", "serial", "--android", "--yes"]
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "uninstall_app request failed" in result.stderr
    assert "private detail" not in result.output
    assert driver.calls == [("uninstall_app", ("example.app",), {})]
    close.assert_awaited_once_with()


@pytest.fixture
def default_config(monkeypatch):
    monkeypatch.delenv("MOBILERUN_CONFIG", raising=False)


@pytest.mark.usefixtures("default_config")
def test_workspace_id_forwards_cloud_install_options(monkeypatch, core_owner):
    from importlib import import_module

    app = App(AppIdentity("pkg", version_name="1"), "App", "app-id")
    phone = fake_device()
    install = AsyncMock(return_value=InstalledApp(AppIdentity("pkg", 1, "1"), "App"))
    info = replace(phone.info(), backend="cloud")
    monkeypatch.setattr(phone, "info", lambda: info)
    monkeypatch.setattr(phone, "install_app", install)
    workspace = Mock(return_value=SimpleNamespace(get_app=AsyncMock(return_value=app)))
    monkeypatch.setattr(
        import_module("mobilerun.cli.devices.app.install"), "Workspace", workspace
    )
    core_owner.side_effect = None
    core_owner.return_value = phone
    result = CliRunner().invoke(
        cli,
        [
            "device",
            "app",
            "install",
            "--cloud",
            "phone",
            "--app-id",
            "app-id",
            "--no-grant",
            "--reinstall",
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    workspace.assert_called_once_with(base_url=None)
    # This checks argument wiring only; a real cloud install rejects --no-grant.
    install.assert_awaited_once_with(
        AppIdentity("pkg", version_name="1"),
        reinstall=True,
        grant_permissions=False,
    )


@pytest.mark.usefixtures("default_config")
def test_local_workspace_id_rejected_before_lookup(monkeypatch, core_owner):
    lookup = AsyncMock()
    monkeypatch.setattr(Workspace, "get_app", lookup)
    core_owner.side_effect = None
    core_owner.return_value = fake_device()
    result = CliRunner().invoke(
        cli, ["device", "app", "install", "--device", "usb", "--app-id", "id"]
    )
    assert result.exit_code != 0
    assert "local APK" in result.stderr
    lookup.assert_not_awaited()


@pytest.mark.usefixtures("default_config")
def test_ios_cli_distinguishes_timeout_from_empty_tree(core_owner):
    failed_driver = FakeDriver(platform="ios", failures={"get_ui_tree": TimeoutError()})
    empty_driver = FakeDriver(platform="ios", ui_tree={"a11y_tree": []})
    core_owner.side_effect = [
        fake_device(driver=failed_driver, platform="ios"),
        fake_device(driver=empty_driver, platform="ios"),
    ]
    args = ["device", "screen", "ui", "--ios", "http://ios.test"]
    failed = CliRunner().invoke(cli, args)
    assert failed.exit_code != 0
    assert "timed out" in failed.stderr.lower()
    empty = CliRunner().invoke(cli, args)
    assert empty.exit_code == 0 and "No UI elements found" in empty.stdout


@pytest.mark.usefixtures("default_config")
def test_env_status_ignores_broken_credentials(monkeypatch, tmp_path):
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setattr(
        Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner", user_id="user", auth_method="api_key"
            )
        ),
    )
    path = tmp_path / "broken"
    path.write_text("{")
    monkeypatch.setattr(LoginStore, "from_settings", lambda: LoginStore(path))
    result = CliRunner().invoke(
        cli, ["account", "status", "--json"], env={"MOBILERUN_API_KEY": "test-only-key"}
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["source"] == "environment"
    assert "test-only-key" not in result.output


@pytest.mark.usefixtures("default_config")
def test_partial_json_upload_reports_each_input(monkeypatch, tmp_path):
    paths = [tmp_path / name for name in ("first", "bad", "last")]
    for path in paths:
        path.touch()
    monkeypatch.setattr(
        Workspace,
        "upload_file",
        AsyncMock(
            side_effect=[
                SimpleNamespace(id="one", name="first"),
                ValueError("private detail"),
                SimpleNamespace(id="three", name="last"),
            ]
        ),
    )
    result = CliRunner().invoke(
        cli,
        [
            "workspace",
            "files",
            "upload",
            "--json",
            "--yes",
            *map(str, paths),
        ],
    )
    assert result.exit_code != 0
    first, failed, last = json.loads(result.stdout)
    assert first["id"] == "one" and last["id"] == "three"
    assert failed["path"] == str(paths[1]) and failed["status"] == "failed"
    assert "private detail" not in result.output
