"""Resource release, batch cleanup and workspace mutations through Click."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner

import mobilerun.cli.mailbox as mailbox
import mobilerun.cli.phone_number as number
import mobilerun.cli.proxy as proxy
import mobilerun.cli.workspace as workspace
from mobilerun.cli.app import cli


def test_proxy_release_continues_after_failure_and_returns_json_array(monkeypatch):
    cancel = AsyncMock(side_effect=[RuntimeError("secret"), None])
    monkeypatch.setattr(proxy, "release_connect_proxy", cancel)
    result = CliRunner().invoke(
        cli, ["proxy", "release", "one", "two", "--yes", "--json"]
    )
    assert result.exit_code == 1
    assert json.loads(result.stdout) == [
        {
            "id": "one",
            "status": "failed",
            "error": "unexpected failure (use --debug for details)",
        },
        {"id": "two", "status": "released"},
    ]
    assert cancel.await_count == 2


def test_proxy_release_selects_multiple_and_confirms_once(monkeypatch):
    from mobilerun.cli.base import menu, safety
    from mobilerun.cli.base.prompts import SelectChoice

    cancel = AsyncMock()
    confirm = AsyncMock(return_value=True)
    monkeypatch.setattr(proxy, "release_connect_proxy", cancel)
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


def test_proxy_release_empty_selection_aborts(monkeypatch):
    from mobilerun.cli.base import menu
    from mobilerun.cli.base.prompts import SelectChoice

    cancel = AsyncMock()
    monkeypatch.setattr(proxy, "release_connect_proxy", cancel)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    argument = proxy.proxy.commands["release"].params[0]
    monkeypatch.setattr(argument, "choices", lambda ctx: [SelectChoice("one", "one")])
    monkeypatch.setattr(menu, "multi_select_prompt", lambda *args: [])
    result = CliRunner().invoke(cli, ["proxy", "release"])
    assert result.exit_code == 0
    assert "Cancelled" in result.output
    cancel.assert_not_awaited()


@pytest.mark.parametrize(
    "signal,code",
    [(click.Abort(), 130), (click.exceptions.Exit(7), 7)],
    ids=["abort", "exit"],
)
def test_click_signal_stops_batch(monkeypatch, signal, code):
    cancel = AsyncMock(side_effect=[signal, None])
    monkeypatch.setattr(proxy, "release_connect_proxy", cancel)
    result = CliRunner().invoke(cli, ["proxy", "release", "one", "two", "--yes"])
    assert result.exit_code == code
    assert cancel.await_count == 1


def test_duplicate_ids_are_processed_once(monkeypatch):
    cancel = AsyncMock()
    monkeypatch.setattr(proxy, "release_connect_proxy", cancel)
    result = CliRunner().invoke(
        cli, ["proxy", "release", "one", "two", "one", "--yes", "--json"]
    )
    assert result.exit_code == 0
    assert [item["id"] for item in json.loads(result.stdout)] == ["one", "two"]
    assert cancel.await_count == 2


def test_picker_output_does_not_contaminate_json(monkeypatch):
    from mobilerun.cli.base import menu
    from mobilerun.cli.base.prompts import SelectChoice

    monkeypatch.setattr(proxy, "release_connect_proxy", AsyncMock())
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
def test_batch_commands_process_in_order_with_billing_and_safe_json(
    monkeypatch, command
):
    import mobilerun.cli.mailbox as mailbox
    import mobilerun.cli.phone_number as number
    import mobilerun.cli.workspace as workspace
    from mobilerun.models.billing import Billing

    calls = []

    async def process(item_id, **kwargs):
        calls.append((item_id, kwargs))
        if item_id in ("one", "device-one"):
            raise RuntimeError("private server detail")
        return NS(data=NS(state="released", status="released"))

    operation = AsyncMock(side_effect=process)
    billing = Billing.NO_COMMERCE
    if command == ("proxy", "release"):
        monkeypatch.setattr(proxy, "release_connect_proxy", operation)
    elif command == ("number", "release") or command == ("mailbox", "release"):
        module, name = (
            (number, "PhoneNumber") if command[0] == "number" else (mailbox, "Mailbox")
        )

        def factory(item_id, **kwargs):
            async def release():
                return await operation(item_id, **kwargs)

            return NS(release=release)

        monkeypatch.setattr(module, name, factory)
    elif command == ("number", "unbind"):
        client = NS(
            numbers=NS(
                retrieve=AsyncMock(
                    side_effect=lambda item_id: NS(
                        data=NS(device_binding=NS(device_id=f"device-{item_id}"))
                    )
                )
            ),
            devices=NS(
                number=NS(
                    retrieve=AsyncMock(
                        side_effect=lambda device_id: NS(
                            binding=NS(number_id=device_id.removeprefix("device-"))
                        )
                    ),
                    unbind=operation,
                )
            ),
        )

        def open_client(*, billing):
            assert billing is Billing.NO_COMMERCE
            return nullcontext(client)

        monkeypatch.setattr(number, "cloud_client", open_client)
    else:
        monkeypatch.setattr(
            workspace.Workspace,
            "delete_file" if command[1] == "files" else "delete_app",
            operation,
        )
    args = [*command, "one", "two", "--yes", "--json"]
    if command[0] != "workspace":
        args += ["--billing", "no_commerce"]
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
    expected_ids = (
        ["device-one", "device-two"]
        if command == ("number", "unbind")
        else ["one", "two"]
    )
    assert [item for item, _ in calls] == expected_ids
    for _, kwargs in calls:
        if command[0] == "workspace" or command == ("number", "unbind"):
            assert kwargs == {}
        else:
            assert kwargs == {"billing": billing}


def test_number_release_reports_not_cancellable_per_item(monkeypatch):
    import mobilerun.cli.phone_number as number
    from mobilerun.errors.cloud import NumberNotCancellable

    async def release(item):
        if item == "one":
            raise NumberNotCancellable(operation="Release number", status=409)
        return NS(data=NS(state="released"))

    monkeypatch.setattr(
        number, "PhoneNumber", lambda item, **kw: NS(release=lambda: release(item))
    )
    result = CliRunner().invoke(
        cli, ["number", "release", "one", "two", "--yes", "--json"]
    )
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert "This number can't be released" in data[0]["error"]
    assert data[1] == {"id": "two", "status": "released"}


@pytest.mark.parametrize("resource,noun", [("files", "file"), ("apps", "app")])
def test_workspace_batch_confirmation_uses_full_noun(monkeypatch, resource, noun):
    import mobilerun.cli.workspace as workspace
    from mobilerun.cli.base import menu, safety

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", AsyncMock(return_value=True))
    monkeypatch.setattr(workspace.Workspace, f"delete_{noun}", AsyncMock())
    command = "rm" if resource == "files" else "remove"
    result = CliRunner().invoke(cli, ["workspace", resource, command, "one", "two"])
    assert result.exit_code == 0
    assert f"Delete 2 workspace {noun}s: one, two." in result.stderr
    assert f"Workspace {noun} one: deleted" in result.stdout


def test_empty_json_picker_cancels_on_stderr(monkeypatch):
    from mobilerun.cli.base import menu
    from mobilerun.cli.base.prompts import SelectChoice

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    argument = proxy.proxy.commands["release"].params[0]
    monkeypatch.setattr(argument, "choices", lambda ctx: [SelectChoice("one", "one")])
    monkeypatch.setattr(menu, "multi_select_prompt", lambda *args: [])
    result = CliRunner().invoke(cli, ["proxy", "release", "--json"])
    assert result.exit_code == 0
    assert result.stdout == ""
    assert "Cancelled." in result.stderr


def test_workspace_download_and_rm_alias(monkeypatch):
    download = AsyncMock(return_value=Path("/tmp/saved"))
    monkeypatch.setattr(workspace.Workspace, "download_file", download)
    result = CliRunner().invoke(
        workspace.workspace, ["files", "download", "f1", "/tmp/out"]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "/tmp/saved"
    assert "Downloading" in result.stderr
    download.assert_awaited_once_with("f1", "/tmp/out")
    help_text = CliRunner().invoke(workspace.workspace, ["files", "--help"]).output
    assert "rm " in help_text and "remove " not in help_text
    delete = AsyncMock()
    monkeypatch.setattr(workspace.Workspace, "delete_file", delete)
    assert (
        CliRunner()
        .invoke(workspace.workspace, ["files", "remove", "f1", "--yes"])
        .exit_code
        == 0
    )
    delete.assert_awaited_once_with("f1")


def test_proxy_release_confirmation_and_json(monkeypatch):
    cancel = AsyncMock()
    monkeypatch.setattr(proxy, "release_connect_proxy", cancel)
    runner = CliRunner()
    assert runner.invoke(proxy.proxy, ["release", "p1"]).exit_code != 0
    cancel.assert_not_awaited()
    result = runner.invoke(proxy.proxy, ["release", "p1", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [{"id": "p1", "status": "released"}]
    cancel.assert_awaited_once()


def test_release_json(monkeypatch):
    for module, group, name, resource in (
        (number, number.number, "PhoneNumber", "n1"),
        (mailbox, mailbox.mailbox, "Mailbox", "m1"),
    ):
        monkeypatch.setattr(
            module,
            name,
            lambda *a, **k: NS(
                release=AsyncMock(
                    return_value=NS(
                        data=NS(state="cancel_scheduled", status="cancel_scheduled")
                    )
                )
            ),
        )
        result = CliRunner().invoke(group, ["release", resource, "--yes", "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == [
            {
                "id": resource,
                "status": "cancel_scheduled",
            }
        ]


def test_workspace_json_operations_and_interactive_confirmation(monkeypatch, tmp_path):
    from mobilerun.cli.base import billing, menu

    path = tmp_path / "input.txt"
    path.write_text("hello")
    monkeypatch.setattr(
        workspace.Workspace,
        "upload_file",
        AsyncMock(return_value=NS(id="f1", name="input.txt")),
    )
    monkeypatch.setattr(
        workspace.Workspace,
        "download_file",
        AsyncMock(return_value=tmp_path / "input.txt"),
    )
    monkeypatch.setattr(workspace.Workspace, "delete_file", AsyncMock())
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(billing, "can_prompt", lambda _: True)
    from mobilerun.cli.base import safety

    async def confirm(message, **kwargs):
        print(message)
        return True

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    runner = CliRunner()
    for args, status in (
        (["upload", str(path), "--billing", "paid"], "uploaded"),
        (["download", "f1"], "downloaded"),
        (["rm", "f1"], "deleted"),
    ):
        result = runner.invoke(
            workspace.workspace, ["files", *args, "--json"], input="y\n"
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert (payload[0] if status in {"uploaded", "deleted"} else payload)[
            "status"
        ] == status
        if status == "uploaded":
            assert "charges may apply" in result.stderr
        if status == "deleted":
            assert "Continue?" in result.stderr


def test_proxy_cancel_wrapper_sdk_and_error_mapping(monkeypatch):
    import asyncio

    import httpx
    import pytest
    from mobilerun_sdk import APIStatusError

    from mobilerun.clients.cloud.resources.proxies import Proxies
    from mobilerun.clients.cloud.transport import client as connection
    from mobilerun.errors.cloud import CloudResourceNotFound
    from mobilerun.models.billing import Billing

    cancel = AsyncMock()
    context = AsyncMock()
    context.__aenter__.return_value = NS(connect=NS(proxies=NS(cancel=cancel)))
    monkeypatch.setattr(connection, "cloud_client", lambda *a, **k: context)
    proxies = Proxies(billing=Billing.NO_COMMERCE)
    asyncio.run(proxies.cancel("p1"))
    cancel.assert_awaited_once_with("p1")
    response = httpx.Response(
        404, request=httpx.Request("DELETE", "https://example.test/proxy")
    )
    cancel.side_effect = APIStatusError(
        "secret server response", response=response, body=None
    )
    with pytest.raises(CloudResourceNotFound) as exc:
        asyncio.run(proxies.cancel("p1"))
    assert "secret server response" not in str(exc.value)


def test_confirmed_number_and_mailbox_release_json_is_clean(monkeypatch):
    from mobilerun.cli.base import menu

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    from mobilerun.cli.base import safety

    async def confirm(message, **kwargs):
        print(message)
        return True

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    for module, group, name in (
        (number, number.number, "PhoneNumber"),
        (mailbox, mailbox.mailbox, "Mailbox"),
    ):
        monkeypatch.setattr(
            module,
            name,
            lambda *a, **k: NS(
                release=AsyncMock(
                    return_value=NS(
                        data=NS(state="cancel_scheduled", status="cancel_scheduled")
                    )
                )
            ),
        )
        result = CliRunner().invoke(group, ["release", "r1", "--json"], input="y\n")
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == [{"id": "r1", "status": "cancel_scheduled"}]
        assert "Continue?" in result.stderr


def test_workspace_apps_mutation_json(monkeypatch, tmp_path):
    from mobilerun_core import AppIdentity

    from mobilerun.cli.base import menu
    from mobilerun.models import App

    apk = tmp_path / "a.apk"
    apk.write_bytes(b"apk")
    monkeypatch.setattr(
        workspace.Workspace,
        "upload_app",
        AsyncMock(return_value=App(AppIdentity("pkg"), "App", "a1")),
    )
    monkeypatch.setattr(workspace.Workspace, "delete_app", AsyncMock())
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    from mobilerun.cli.base import safety

    async def confirm(message, **kwargs):
        print(message)
        return True

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    runner = CliRunner()
    result = runner.invoke(
        workspace.workspace,
        ["apps", "upload", str(apk), "--json", "--billing", "paid", "--yes"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == "a1"
    assert "Uploading" in result.stderr
    result = runner.invoke(
        workspace.workspace, ["apps", "remove", "a1", "--json"], input="y\n"
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [{"id": "a1", "status": "deleted"}]
    assert "Continue?" in result.stderr
