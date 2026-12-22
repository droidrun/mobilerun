"""Human-readable and machine-readable command output."""

import importlib
import json
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncMobilerun, DeviceDescriptor, LocalDevices

from mobilerun.cli.base.errors import render_error
from tests.support.async_listing import listing_mock


def use_run(monkeypatch, module, **namespaces):
    @asynccontextmanager
    async def owner(**kwargs):
        yield NS(**namespaces)

    name = "core_session" if hasattr(module, "core_session") else "AsyncMobilerun"
    monkeypatch.setattr(module, name, owner)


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
    assert short.stdout == "Skills · 1\n\nsample    First sentence\n"
    assert "Second sentence" not in short.stdout
    assert "Second sentence" in runner.invoke(module.list_command, ["--long"]).stdout
    assert (
        json.loads(runner.invoke(module.list_command, ["--json"]).stdout)[0]["name"]
        == "sample"
    )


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

    proxy = NS(
        id="proxy-1",
        name="Proxy 1",
        status="active",
        country="DE",
        type="mobile",
        password="secret",
        billing_mode="standalone_paid",
    )
    use_run(monkeypatch, module, proxies=NS(connect=AsyncMock(return_value=proxy)))
    monkeypatch.setattr(module, "list_proxies", AsyncMock(return_value=[proxy]))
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
    import mobilerun.cli.proxy as module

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

    async def list_page(*, page, page_size, **kwargs):
        rows = [
            NS(
                id=row["id"],
                name=row["name"],
                country=row["country"],
                status=row["status"],
                type=row["type"],
                billing_mode=row.get("billingMode"),
            )
            for row in pages[page - 1]
        ]
        return NS(items=rows, pagination=NS(has_next=page < len(pages)))

    sdk = NS(connect=NS(proxies=NS(list=list_page)))

    @asynccontextmanager
    async def owner():
        async with AsyncMobilerun(client=sdk) as run:
            yield run

    monkeypatch.setattr(module, "AsyncMobilerun", owner)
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


def test_device_list_uses_shared_renderer(
    no_cloud_login, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        module,
        "discover_devices",
        AsyncMock(
            return_value=[
                DeviceDescriptor(
                    "serial", "local-android-adb", "android", state="device"
                )
            ]
        ),
    )
    result = CliRunner().invoke(module.devices)
    assert result.exit_code == 0, result.output
    assert result.stdout == "Local devices · 1\n\nserial    device\n"


def test_number_list_plain_and_json(monkeypatch):
    import mobilerun.cli.phone_number as module

    rows = [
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
    ]

    async def list_numbers():
        for row in rows:
            yield row

    use_run(monkeypatch, module, phone_numbers=NS(list=list_numbers))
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


def test_mailbox_list_renders_data_and_empty_hint(monkeypatch):
    import mobilerun.cli.mailbox as module

    listing = listing_mock([NS(id="m1", address="me@example.test", status="active")])
    use_run(monkeypatch, module, mailboxes=NS(list=listing))
    runner = CliRunner()
    result = runner.invoke(module.mailbox, ["list"], env={"NO_COLOR": "1"})
    assert (
        result.exit_code == 0
        and "me@example.test" in result.stdout
        and "● active" in result.stdout
    )
    machine = runner.invoke(module.mailbox, ["list", "--json"])
    assert machine.exit_code == 0 and json.loads(machine.stdout)[0]["id"] == "m1"
    listing.return_value = []
    result = runner.invoke(module.mailbox, ["list"], env={"NO_COLOR": "1"})
    assert result.stdout == "No mailboxes yet.\nCreate one: mobilerun mailbox create\n"


def test_workspace_files_list_plain(monkeypatch):
    from datetime import datetime, timezone

    from mobilerun_core.models.files import WorkspaceFile

    import mobilerun.cli.workspace as module

    use_run(
        monkeypatch,
        module,
        workspace=NS(
            list_files=AsyncMock(
                return_value=[
                    WorkspaceFile(
                        "abcdefgh-1234",
                        "photo.png",
                        "image/png",
                        42,
                        datetime.now(timezone.utc),
                    )
                ]
            )
        ),
    )
    result = CliRunner().invoke(
        module.workspace, ["files", "list"], env={"NO_COLOR": "1"}
    )
    assert result.stdout == "Files · 1\n\nphoto.png    42    abcdefgh-1234\n"
    result = CliRunner().invoke(module.workspace, ["files", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)[0]["id"] == "abcdefgh-1234"
