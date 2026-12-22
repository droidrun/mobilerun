"""Resource release, batch cleanup and workspace mutations through Click."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import click
import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import ConflictError

import mobilerun.cli.mailbox as mailbox
import mobilerun.cli.phone_number as number
import mobilerun.cli.proxy as proxy
import mobilerun.cli.workspace as workspace
from mobilerun.cli.app import cli

pytestmark = pytest.mark.usefixtures("no_cloud_login")


def patch_resource(monkeypatch, module, family, operation, method="release"):
    async def connect(item_id):
        return NS(**{method: lambda: operation(item_id)})

    run = NS(**{family: NS(connect=connect)})
    context = AsyncMock()
    context.__aenter__.return_value = run
    monkeypatch.setattr(module, "AsyncMobilerun", lambda: context)


def patch_workspace(monkeypatch, **operations):
    @asynccontextmanager
    async def session():
        yield NS(workspace=NS(**operations))

    monkeypatch.setattr(workspace, "AsyncMobilerun", session)


def test_proxy_release_selects_multiple_and_confirms_once(monkeypatch):
    from mobilerun.cli.base import menu, safety
    from mobilerun.models.cli import SelectChoice

    cancel = AsyncMock()
    confirm = AsyncMock(return_value=True)
    patch_resource(monkeypatch, proxy, "proxies", cancel)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    argument = proxy.proxy.commands["release"].params[0]
    monkeypatch.setattr(
        argument,
        "choices",
        lambda ctx: [SelectChoice("one", "one"), SelectChoice("two", "two")],
    )
    monkeypatch.setattr(menu, "multi_select_prompt", lambda *args: ["one", "two"])
    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    result = CliRunner().invoke(cli, ["proxy", "release", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [
        {"id": "one", "status": "released"},
        {"id": "two", "status": "released"},
    ]
    assert "Release 2 proxies: one, two" in result.stderr
    assert confirm.await_count == 1
    assert cancel.await_count == 2


@pytest.mark.parametrize("as_json", [False, True], ids=["human", "json"])
def test_proxy_release_empty_selection_aborts(monkeypatch, as_json):
    from mobilerun.cli.base import menu
    from mobilerun.models.cli import SelectChoice

    cancel = AsyncMock()
    patch_resource(monkeypatch, proxy, "proxies", cancel)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    argument = proxy.proxy.commands["release"].params[0]
    monkeypatch.setattr(argument, "choices", lambda ctx: [SelectChoice("one", "one")])
    monkeypatch.setattr(menu, "multi_select_prompt", lambda *args: [])
    result = CliRunner().invoke(
        cli, ["proxy", "release", *(["--json"] if as_json else [])]
    )
    assert result.exit_code == 0
    assert "Cancelled" in (result.stderr if as_json else result.output)
    if as_json:
        assert result.stdout == ""
    cancel.assert_not_awaited()


@pytest.mark.parametrize(
    "signal,code",
    [(click.Abort(), 130), (click.exceptions.Exit(7), 7)],
    ids=["abort", "exit"],
)
def test_click_signal_stops_batch(monkeypatch, signal, code):
    cancel = AsyncMock(side_effect=[signal, None])
    patch_resource(monkeypatch, proxy, "proxies", cancel)
    result = CliRunner().invoke(cli, ["proxy", "release", "one", "two", "--yes"])
    assert result.exit_code == code
    assert cancel.await_count == 1


def test_duplicate_ids_are_processed_once(monkeypatch):
    cancel = AsyncMock()
    patch_resource(monkeypatch, proxy, "proxies", cancel)
    result = CliRunner().invoke(
        cli, ["proxy", "release", "one", "two", "one", "--yes", "--json"]
    )
    assert result.exit_code == 0
    assert [item["id"] for item in json.loads(result.stdout)] == ["one", "two"]
    assert cancel.await_count == 2


def test_picker_output_does_not_contaminate_json(monkeypatch):
    from mobilerun.cli.base import menu
    from mobilerun.models.cli import SelectChoice

    patch_resource(monkeypatch, proxy, "proxies", AsyncMock())
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    argument = proxy.proxy.commands["release"].params[0]
    monkeypatch.setattr(argument, "choices", lambda ctx: [SelectChoice("one", "one")])

    def picker(*args):
        print("PICKER")
        return ["one"]

    monkeypatch.setattr(menu, "multi_select_prompt", picker)
    result = CliRunner().invoke(cli, ["proxy", "release", "--yes", "--json"])
    assert json.loads(result.stdout) == [{"id": "one", "status": "released"}]
    assert "PICKER" in result.stderr


@pytest.mark.parametrize(
    "command",
    [
        ("proxy", "release"),
        ("number", "release"),
        ("number", "unbind"),
        ("mailbox", "release"),
        ("workspace", "files", "rm"),
        ("workspace", "files", "remove"),
        ("workspace", "apps", "remove"),
    ],
)
def test_batch_commands_process_in_order_with_safe_json(monkeypatch, command):
    import mobilerun.cli.phone_number as number

    calls = []

    async def process(item_id, **kwargs):
        calls.append((item_id, kwargs))
        if item_id in ("one", "device-one"):
            raise RuntimeError("private server detail")
        return (
            True
            if command == ("number", "unbind")
            else (
                "released"
                if command in (("number", "release"), ("mailbox", "release"))
                else None
            )
        )

    operation = AsyncMock(side_effect=process)
    if command == ("proxy", "release"):
        patch_resource(monkeypatch, proxy, "proxies", operation)
    elif command == ("mailbox", "release"):
        patch_resource(monkeypatch, mailbox, "mailboxes", operation)
    elif command == ("number", "release"):
        patch_resource(monkeypatch, number, "phone_numbers", operation)
    elif command == ("number", "unbind"):
        patch_resource(monkeypatch, number, "phone_numbers", operation, "detach")
    else:
        patch_workspace(
            monkeypatch,
            **{"delete_file" if command[1] == "files" else "delete_app": operation},
        )
    args = [*command, "one", "two", "--yes", "--json"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1, result.output
    status = (
        "unbound"
        if command == ("number", "unbind")
        else ("deleted" if command[0] == "workspace" else "released")
    )
    assert json.loads(result.stdout) == [
        {
            "id": "one",
            "status": "failed",
            "error": "unexpected failure (use --debug for details)",
        },
        {"id": "two", "status": status},
    ]
    expected_ids = ["one", "two"]
    assert [item for item, _ in calls] == expected_ids
    for _, kwargs in calls:
        assert kwargs == {}


def test_number_release_reports_not_cancellable_per_item(monkeypatch):

    async def release(item):
        if item == "one":
            raise ConflictError(
                "cannot release",
                response=httpx.Response(
                    409, request=httpx.Request("DELETE", "https://example.test")
                ),
                body=None,
            )
        return "released"

    async def connect(item):
        return NS(release=lambda: release(item))

    run = AsyncMock()
    run.__aenter__.return_value = NS(phone_numbers=NS(connect=connect))
    monkeypatch.setattr(number, "AsyncMobilerun", lambda: run)
    result = CliRunner().invoke(
        cli, ["number", "release", "one", "two", "--yes", "--json"]
    )
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert "ConflictError (HTTP 409): cannot release" in data[0]["error"]
    assert data[1] == {"id": "two", "status": "released"}


def test_workspace_download_and_rm_alias(monkeypatch):
    download = AsyncMock(return_value=Path("/tmp/saved"))
    delete = AsyncMock()
    patch_workspace(monkeypatch, download_file=download, delete_file=delete)
    result = CliRunner().invoke(
        workspace.workspace, ["files", "download", "f1", "/tmp/out"]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "/tmp/saved"
    assert "Downloading" in result.stderr
    download.assert_awaited_once_with("f1", "/tmp/out")
    machine = CliRunner().invoke(
        workspace.workspace, ["files", "download", "f1", "/tmp/out", "--json"]
    )
    assert machine.exit_code == 0, machine.output
    assert json.loads(machine.stdout) == {
        "id": "f1",
        "status": "downloaded",
        "path": "/tmp/saved",
    }
    help_text = CliRunner().invoke(workspace.workspace, ["files", "--help"]).output
    assert "rm " in help_text and "remove " not in help_text
    assert (
        CliRunner()
        .invoke(workspace.workspace, ["files", "remove", "f1", "--yes"])
        .exit_code
        == 0
    )
    delete.assert_awaited_once_with("f1")
