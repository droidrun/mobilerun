"""Human-readable and machine-readable command output."""

import asyncio
import importlib
import json
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AppOperationError,
    AsyncMobilerun,
    DeviceDescriptor,
    LocalDevices,
)
from mobilerun_sdk.types.connect.proxy_list_response import ProxyListResponse

from mobilerun.cli.base import menu
from mobilerun.cli.base.errors import render_error
from mobilerun.cli.devices.utils.connection import discovery
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.clients.local.login_store import LoginStore
from tests.support.devices import FakeDriver, fake_device


def test_render_output_and_streams(monkeypatch):
    from mobilerun.cli.base import render

    @click.command()
    def command():
        render.heading(2, "app")
        render.bullets(["First", "Second"])
        render.kv([("Account", "person")])
        render.success("Done")
        render.warn("Caution")
        render.error("Failed")
        with render.spinner("Working"):
            pass

    monkeypatch.setenv("NO_COLOR", "1")
    result = CliRunner().invoke(command, color=True)
    assert result.exit_code == 0
    assert "Apps · 2" in result.stdout
    assert "  • First" in result.stdout
    assert "Account: person" in result.stdout
    assert "✓ Done" in result.stdout and "! Caution" in result.stdout
    assert "✗ Failed" in result.stderr
    assert "Working" not in result.output
    assert "\x1b[" not in result.output


def test_skills_list_short_long_and_json(monkeypatch):

    from mobilerun.skills.bundle import Skill

    module = importlib.import_module("mobilerun.skills.cli.list")
    monkeypatch.setattr(module, "get_settings", lambda: NS(MOBILERUN_AGENTS={}))
    monkeypatch.setattr(
        module,
        "list_skills",
        lambda: [
            Skill(
                name="sample",
                description="First sentence. Second sentence.",
                path=Path("sample"),
            )
        ],
    )
    runner = CliRunner()
    short = runner.invoke(module.list_command)
    assert "Skills · 1" in short.stdout and "sample" in short.stdout
    assert "Second sentence" not in short.stdout
    assert "Second sentence" in runner.invoke(module.list_command, ["--long"]).stdout
    assert (
        json.loads(runner.invoke(module.list_command, ["--json"]).stdout)[0]["name"]
        == "sample"
    )


def test_macro_list_missing_directory_and_json(tmp_path, monkeypatch):

    command = importlib.import_module("mobilerun.macro.cli.list").list
    missing = str(tmp_path / "missing")
    runner = CliRunner()
    for args in ([missing], [missing, "--json"]):
        result = runner.invoke(command, args)
        assert result.exit_code == 1
        assert f"Macro directory not found: {missing}" in result.output
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(command)
    assert result.exit_code == 0 and "No macros" in result.stdout
    result = runner.invoke(command, ["--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == []


def test_pool_failure_lists_each_error_on_stderr():
    from mobilerun.errors.base import DeviceError

    @click.command()
    def command():
        first = DeviceError("disconnected")
        first.add_note("device 0: Fake")
        second = DeviceError("offline")
        second.add_note("device 1: Fake")
        render_error(ExceptionGroup("devices failed", [first, second]))

    result = CliRunner().invoke(command)
    assert not result.stdout
    assert result.stderr.splitlines() == [
        "devices failed",
        "✗ device 0: Fake: disconnected",
        "✗ device 1: Fake: offline",
    ]


def test_proxy_list_and_status_show_metadata_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    import mobilerun.cli.proxy as module
    from mobilerun.clients.cloud.resources import proxies

    proxy = NS(
        id="proxy-1",
        name="Proxy 1",
        status="active",
        country="DE",
        type="mobile",
        password="secret",
        billing_mode="standalone_paid",
    )
    monkeypatch.setattr(
        proxies.Proxies,
        "list",
        AsyncMock(return_value=NS(items=[proxy], pagination=NS(has_next=False))),
    )
    monkeypatch.setattr(proxies.Proxies, "retrieve", AsyncMock(return_value=proxy))
    runner = CliRunner()
    human = runner.invoke(module.proxy, ["list"])
    assert (
        "Proxies · 1" in human.stdout
        and "DE" in human.stdout
        and "active" in human.stdout
        and "standalone paid" in human.stdout
    )
    machine = runner.invoke(module.proxy, ["list", "--json"])
    assert json.loads(machine.stdout)[0]["id"] == "proxy-1"
    assert "secret" not in machine.output
    status = runner.invoke(module.proxy, ["status", "proxy-1"])
    assert "● active" in status.stdout and "DE" in status.stdout


@pytest.fixture
def fake_proxy_pages(monkeypatch):
    from mobilerun.clients.cloud.transport import client as connection

    def item(id, **fields):
        return {
            "id": id,
            "country": "de",
            "createdAt": "2026-01-01T00:00:00Z",
            "host": "example.test",
            "name": id,
            "port": 1080,
            "status": "active",
            "type": "mobile",
            "username": "never-print",
            **fields,
        }

    pages = [
        [item("paid-proxy", billingMode="standalone_paid"), item("unknown-proxy")],
        [item("included-proxy", billingMode="included")],
    ]

    async def list_page(*, page, page_size):
        return ProxyListResponse.model_validate(
            {
                "items": pages[page - 1],
                "pagination": {
                    "hasNext": page < 2,
                    "hasPrev": page > 1,
                    "page": page,
                    "pages": 2,
                    "pageSize": page_size,
                    "total": sum(map(len, pages)),
                },
            }
        )

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield NS(connect=NS(proxies=NS(list=list_page)))

    monkeypatch.setattr(connection, "cloud_client", client)
    return pages


@pytest.mark.parametrize("as_json", [False, True])
def test_proxy_list_included_keeps_paging_after_filtered_page(
    fake_proxy_pages, as_json
):
    from mobilerun.cli.proxy import proxy

    args = ["list", "--included"] + (["--json"] if as_json else [])
    result = CliRunner().invoke(proxy, args)
    assert result.exit_code == 0, result.output
    if as_json:
        assert json.loads(result.stdout) == [
            {
                "id": "included-proxy",
                "country": "de",
                "status": "active",
                "type": "mobile",
            }
        ]
    else:
        assert "Proxies · 1" in result.stdout
        assert result.stdout.splitlines()[-1].split()[-1] == "included"
        assert "included-proxy" in result.stdout
        assert (
            "paid-proxy" not in result.stdout and "unknown-proxy" not in result.stdout
        )
    assert "never-print" not in result.output


def test_proxy_menu_dispatches_included_list(monkeypatch, fake_proxy_pages):
    from mobilerun.cli.app import cli

    def select(message, choices):
        assert message == "cli proxy: select a command"
        assert [choice.label for choice in choices] == [
            "bind",
            "countries",
            "create",
            "included",
            "list",
            "release",
            "status",
            "Back",
        ]
        return "included"

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "select_prompt", select)
    result = CliRunner().invoke(cli, ["proxy"], prog_name="cli", catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert "included-proxy" in result.stdout
    assert "paid-proxy" not in result.stdout and "unknown-proxy" not in result.stdout


@pytest.mark.parametrize("as_json", [False, True])
def test_proxy_list_included_empty(fake_proxy_pages, as_json):
    from mobilerun.cli.proxy import proxy

    fake_proxy_pages[1].clear()
    args = ["list", "--included"] + (["--json"] if as_json else [])
    result = CliRunner().invoke(proxy, args)
    assert result.exit_code == 0, result.output
    if as_json:
        assert json.loads(result.stdout) == []
    else:
        assert "No included proxies" in result.stdout
        assert "proxy create" not in result.stdout


def test_number_and_mailbox_lists_show_metadata_and_json(monkeypatch):

    import mobilerun.cli.mailbox as mailbox
    import mobilerun.cli.phone_number as number

    async def cloudphonenumber_rows():
        for row in [
            NS(id="n1", phone_number="+49123", country_code="DE", state="active")
        ]:
            yield row

    monkeypatch.setattr(number.CloudPhoneNumber, "list", cloudphonenumber_rows)

    async def cloudmailbox_rows():
        for row in [NS(id="m1", address="person@example.test", status="active")]:
            yield row

    monkeypatch.setattr(mailbox.CloudMailbox, "list", cloudmailbox_rows)
    for group, primary in [
        (number.number, "+49123"),
        (mailbox.mailbox, "person@example.test"),
    ]:
        human = CliRunner().invoke(group, ["list"])
        assert (
            human.exit_code == 0
            and primary in human.stdout
            and "active" in human.stdout
        )
        machine = CliRunner().invoke(group, ["list", "--json"])
        assert json.loads(machine.stdout)[0]["id"]


def test_doctor_result_starts_with_status_symbol(capsys):
    from mobilerun.cli.doctor import _print_result
    from mobilerun.diagnostics.results import CheckResult, Status

    _print_result(CheckResult(name="ADB", status=Status.PASS, message="Ready"))
    assert capsys.readouterr().out.startswith("✓ ADB: Ready")


def test_auth_status_account_fields(monkeypatch):

    module = importlib.import_module("mobilerun.cli.auth.status")
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setattr(
        module.Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner", user_id="user-1", auth_method="session"
            )
        ),
    )
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(LoginStore, "load", lambda self: {"access_token": "test"})
    monkeypatch.setattr(
        module.DeviceAuthorization,
        "fetch_session",
        AsyncMock(
            return_value={"user": {"email": "person@example.test", "id": "user-1"}}
        ),
    )
    result = CliRunner().invoke(module.whoami)
    assert result.exit_code == 0
    assert "Account: person@example.test" in result.stdout
    assert "User ID: user-1" in result.stdout


def test_spinner_only_uses_tty(monkeypatch):

    from mobilerun.cli.base import render

    class FakeConsole:
        is_terminal = True
        no_color = False

        def status(self, message):
            calls.append(message)
            return nullcontext()

    calls = []
    fake = FakeConsole()
    monkeypatch.setattr(render, "stderr", fake)
    with render.spinner("Working"):
        pass
    assert calls == ["Working"]
    fake.is_terminal = False
    with render.spinner("Hidden"):
        pass
    assert calls == ["Working"]


def test_uninstall_failure_result_is_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mobilerun.cli.devices import device
    from mobilerun.cli.devices.base import selection

    # The ADB route now translates its failure result to this typed core error.
    driver = FakeDriver(
        failures={
            "uninstall_app": AppOperationError(
                "App uninstall failed", reason="DELETE_FAILED_INTERNAL_ERROR"
            )
        }
    )

    @asynccontextmanager
    async def owner(*, hitl_gate, **kwargs):
        async with fake_device(driver=driver, hitl_gate=hitl_gate) as phone:
            yield NS(connect=AsyncMock(return_value=phone))

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    result = CliRunner().invoke(
        device, ["app", "uninstall", "bad.package", "serial", "--android", "--yes"]
    )
    assert driver.calls == [("uninstall_app", ("bad.package",), {})]
    assert result.exit_code == 1
    assert "✓" not in result.stdout
    assert "DELETE_FAILED_INTERNAL_ERROR" in result.stderr


def test_no_color_disables_ansi_on_tty(monkeypatch):
    from io import StringIO

    from rich.console import Console
    from rich.text import Text

    from mobilerun.cli.base import render

    output = StringIO()
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(
        render,
        "stdout",
        Console(file=output, force_terminal=True, color_system="standard"),
    )
    render.bullets([Text("bold name", style="bold red")])
    assert "\x1b[" not in output.getvalue()


def test_device_list_uses_shared_renderer(monkeypatch: pytest.MonkeyPatch) -> None:
    module = importlib.import_module("mobilerun.cli.devices.list")

    monkeypatch.setattr(
        LocalDevices,
        "list_android_devices",
        AsyncMock(
            return_value=[
                DeviceDescriptor(
                    "serial", "local-android-adb", "android", state="device"
                )
            ]
        ),
    )
    monkeypatch.setattr(
        AsyncMobilerun,
        "list_devices",
        AsyncMock(
            return_value=[
                NS(
                    info=lambda: DeviceDescriptor(
                        "serial", "local-android-adb", "android"
                    )
                )
            ]
        ),
    )
    monkeypatch.setattr(discovery.LoginStore, "resolve_api_key", lambda self: None)
    result = CliRunner().invoke(module.devices)
    assert result.exit_code == 0, result.output
    assert result.stdout == "Local devices · 1\n\nserial    device\n"


def test_doctor_summary_uses_status_lines(capsys):
    from mobilerun.cli.doctor import _print_summary
    from mobilerun.diagnostics.results import CheckResult, Status

    _print_summary([CheckResult("ADB", Status.WARN, "Unavailable")])
    assert capsys.readouterr().out.splitlines() == ["! 1 warning", "! ADB: Unavailable"]


def test_number_list_plain_and_json(monkeypatch):
    import mobilerun.cli.phone_number as module

    async def cloudphonenumber_rows():
        for row in [
            NS(
                id="abcdefgh-1234",
                phone_number="+49123",
                country_code="DE",
                state="active",
            ),
            NS(
                id="only-identifier",
                phone_number=None,
                country_code=None,
                state="released",
            ),
        ]:
            yield row

    monkeypatch.setattr(module.CloudPhoneNumber, "list", cloudphonenumber_rows)
    runner = CliRunner()
    human = runner.invoke(module.number, ["list"], env={"NO_COLOR": "1"})
    assert human.exit_code == 0
    assert [line.rstrip() for line in human.stdout.splitlines()] == [
        "Phone numbers · 2",
        "",
        "+49123             DE    ● active      abcdefgh-1234",
        "only-identifier          ○ released",
    ]
    machine = runner.invoke(module.number, ["list", "--json"])
    assert json.loads(machine.stdout)[0]["id"] == "abcdefgh-1234"


def test_mailbox_empty_is_not_warning(monkeypatch):
    import mobilerun.cli.mailbox as module

    async def cloudmailbox_rows():
        for row in []:
            yield row

    monkeypatch.setattr(module.CloudMailbox, "list", cloudmailbox_rows)
    result = CliRunner().invoke(module.mailbox, ["list"], env={"NO_COLOR": "1"})
    assert result.stdout == "No mailboxes yet.\nCreate one: mobilerun mailbox create\n"


def test_workspace_files_list_plain(monkeypatch):
    import mobilerun.cli.workspace as module

    monkeypatch.setattr(
        module.Workspace,
        "list_files",
        AsyncMock(
            return_value=[
                NS(id="abcdefgh-1234", name="photo.png", size_bytes=42),
            ]
        ),
    )
    result = CliRunner().invoke(
        module.workspace, ["files", "list"], env={"NO_COLOR": "1"}
    )
    assert result.stdout == "Files · 1\n\nphoto.png    42    abcdefgh-1234\n"


@pytest.mark.parametrize(
    "action,description",
    [
        ("delete file", "Delete file."),
        ("release mailbox", "Release mailbox."),
    ],
    ids=["file-delete", "mailbox-release"],
)
def test_non_charge_confirmation_omits_billing(monkeypatch, action, description):
    from mobilerun.cli.base.safety import confirm_action_async

    monkeypatch.setattr(menu, "is_interactive", lambda: True)

    @click.command()
    def command():
        asyncio.run(confirm_action_async(action, description, yes=True))

    result = CliRunner().invoke(command)
    assert result.exit_code == 0, result.output
    assert result.stdout == description + "\n"


def test_credentials_list_groups_by_app(monkeypatch):
    import mobilerun.cli.credentials as module

    records = [
        {
            "package": "com.example.app",
            "name": "personal",
            "fields": ["password", "username"],
            "source": "1password",
        },
        {
            "package": "com.example.app",
            "name": "work",
            "fields": ["username"],
            "source": "vault",
        },
    ]
    monkeypatch.setattr(
        module, "_entries", lambda package=None, *, local: [] if local else records
    )
    result = CliRunner().invoke(module.credentials, ["list"], env={"NO_COLOR": "1"})
    assert [line.rstrip() for line in result.stdout.splitlines()] == [
        "Credentials · 2",
        "",
        "com.example.app",
        "  personal    username, password    1password",
        "  work        username              vault",
    ]


def test_skills_list_plain(monkeypatch):

    from mobilerun.skills.bundle import Skill

    module = importlib.import_module("mobilerun.skills.cli.list")
    monkeypatch.setattr(module, "get_settings", lambda: NS(MOBILERUN_AGENTS={}))
    monkeypatch.setattr(
        module,
        "list_skills",
        lambda: [Skill(name="sample", description="Description.", path=Path("sample"))],
    )
    result = CliRunner().invoke(module.list_command, env={"NO_COLOR": "1"})
    assert result.stdout == "Skills · 1\n\nsample    Description.\n"


def test_mailbox_status_uses_status_dot_and_preserves_json(monkeypatch):
    import mobilerun.cli.mailbox as module

    monkeypatch.setattr(
        module.CloudMailbox,
        "get",
        AsyncMock(
            return_value=NS(id="mail-1", status="stopped", address="me@example.com")
        ),
    )
    runner = CliRunner()
    result = runner.invoke(module.mailbox, ["status", "mail-1"], env={"NO_COLOR": "1"})
    assert result.stdout == "me@example.com    ○ stopped    mail-1\n"
    assert (
        json.loads(
            runner.invoke(module.mailbox, ["status", "mail-1", "--json"]).stdout
        )["id"]
        == "mail-1"
    )


def test_proxy_status_is_a_status_not_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mobilerun.cli.proxy as module
    from mobilerun.clients.cloud.resources import proxies

    monkeypatch.setattr(
        proxies.Proxies,
        "retrieve",
        AsyncMock(
            return_value=NS(
                id="proxy-1",
                name="Proxy 1",
                status="active",
                country="DE",
                type="mobile",
                billing_mode=None,
            )
        ),
    )
    result = CliRunner().invoke(
        module.proxy, ["status", "proxy-1"], env={"NO_COLOR": "1"}
    )
    assert result.stdout == "proxy-1    DE    ● active    mobile\n"


def test_task_status_dot_and_relative_timestamp_preserve_json(monkeypatch):
    pytest.importorskip("mobilerun_agents", reason="requires mobilerun-agents add-on")

    module = importlib.import_module("mobilerun_agents.cli.agent.task")
    timestamp = (datetime.now(timezone.utc) - timedelta(minutes=3)).isoformat()
    data = {"status": "running", "created_at": timestamp, "steps": 2}

    @asynccontextmanager
    async def fake_client():
        yield object()

    monkeypatch.setattr(module, "_client", fake_client)
    monkeypatch.setattr(
        module.tasks,
        "status",
        AsyncMock(return_value=NS(model_dump=lambda **kwargs: data)),
    )
    runner = CliRunner()
    result = runner.invoke(module.task, ["status", "task-1"], env={"NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    assert "Status: ● running" in result.stdout
    assert "Created at: 3 min ago" in result.stdout
    assert (
        json.loads(runner.invoke(module.task, ["status", "task-1", "--json"]).stdout)[
            "created_at"
        ]
        == timestamp
    )


def test_included_resources_are_labelled_and_json_unchanged(monkeypatch):
    import mobilerun.cli.mailbox as mailbox
    import mobilerun.cli.phone_number as number

    monkeypatch.setattr(
        number.CloudPhoneNumber, "included_available", AsyncMock(return_value=2)
    )
    monkeypatch.setattr(
        mailbox.CloudMailbox, "included_available", AsyncMock(return_value=3)
    )
    runner = CliRunner()
    assert (
        runner.invoke(number.number, ["included", "--country", "US"]).stdout
        == "Included numbers (US): 2 remaining\n"
    )
    assert json.loads(
        runner.invoke(number.number, ["included", "--country", "US", "--json"]).stdout
    ) == {"country": "US", "remaining": 2}
    assert (
        runner.invoke(mailbox.mailbox, ["included"]).stdout
        == "Included mailboxes: 3 remaining\n"
    )
    assert json.loads(
        runner.invoke(mailbox.mailbox, ["included", "--json"]).stdout
    ) == {"remaining": 3}


def test_workspace_delete_acknowledges_and_preserves_json(monkeypatch):
    import mobilerun.cli.workspace as module

    monkeypatch.setattr(module.Workspace, "delete_file", AsyncMock())
    runner = CliRunner()
    result = runner.invoke(
        module.workspace, ["files", "rm", "file-1", "--yes"], env={"NO_COLOR": "1"}
    )
    assert result.stdout == "✓ Workspace file file-1: deleted\n"
    assert json.loads(
        runner.invoke(
            module.workspace, ["files", "rm", "file-1", "--yes", "--json"]
        ).stdout
    ) == [{"id": "file-1", "status": "deleted"}]
