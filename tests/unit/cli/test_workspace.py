"""Workspace resources and device file and app commands."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import Workspace as CoreWorkspace

from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import selection
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.clients.local.login_store import LoginStore
from tests.support.devices import FakeDriver, fake_device


def test_workspace_current_table_and_json(monkeypatch):
    from mobilerun_core.models.workspace_info import WorkspaceInfo

    info = WorkspaceInfo(
        owner_id="owner-1", user_id="user-1", auth_method="api_key", api_key_id="key-1"
    )
    monkeypatch.setattr(CoreWorkspace, "info", AsyncMock(return_value=info))
    runner = CliRunner()
    result = runner.invoke(cli, ["workspace", "current"])
    assert result.exit_code == 0, result.output
    assert "owner-1" in result.output and "user-1" in result.output
    result = runner.invoke(cli, ["workspace", "current", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["owner_id"] == "owner-1"


def test_workspace_current_requires_login(monkeypatch):
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(LoginStore, "load", lambda self: None)
    result = CliRunner().invoke(cli, ["workspace", "current"])
    assert result.exit_code != 0
    assert "Not logged in (run `mobilerun account login`)" in result.output


@pytest.fixture
def core_owner(fake_cloud_login, monkeypatch):
    connect = AsyncMock(side_effect=AssertionError("unexpected device connection"))
    workspace = SimpleNamespace(get_app=AsyncMock())

    @asynccontextmanager
    async def owner(**kwargs):
        phones = []

        async def attach(*args, **kwargs):
            phone = await connect(*args, **kwargs)
            phones.append(phone)
            return phone

        try:
            yield SimpleNamespace(connect=attach, workspace=workspace)
        finally:
            for phone in phones:
                await phone.aclose()

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    connect.workspace = workspace
    return connect


@pytest.fixture
def default_config(monkeypatch):
    monkeypatch.delenv("MOBILERUN_CONFIG", raising=False)


@pytest.mark.usefixtures("default_config")
def test_local_workspace_id_rejected_before_lookup(monkeypatch, core_owner):
    lookup = AsyncMock()
    monkeypatch.setattr(CoreWorkspace, "get_app", lookup)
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
    from mobilerun_core.models.workspace_info import WorkspaceInfo

    monkeypatch.setattr(
        CoreWorkspace,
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
        CoreWorkspace,
        "upload_file",
        AsyncMock(
            side_effect=[
                SimpleNamespace(file_id="one", filename="first"),
                ValueError("private detail"),
                SimpleNamespace(file_id="three", filename="last"),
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
