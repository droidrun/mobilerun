"""Consent, JSON and prompt contracts across CLI mutations."""

import json
from contextlib import asynccontextmanager
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, create_autospec

import click
import pytest
from click.testing import CliRunner
from mobilerun_core.resources.mailbox import CloudMailbox, Mailboxes
from mobilerun_core.resources.phone_number import CloudPhoneNumber, PhoneNumbers
from mobilerun_core.resources.proxy import CloudConnectProxy, Proxies

from mobilerun.addons import plugins
from mobilerun.cli.app import cli
from mobilerun.cli.base import menu, safety
from mobilerun.cli.base.billing import paid
from mobilerun.models.billing import Billing

RENTAL = ("included", "included_only", "rent")
PHONE = ("auto", "subscription", "minute")


@pytest.mark.parametrize(
    "path,module,target,args,expected,charges,plans",
    [
        (
            "device cloud create",
            None,
            "devices.create_cloud",
            ["--proxy", "px"],
            {"id": "item", "name": "asset", "state": "running"},
            "phone minutes",
            PHONE,
        ),
        (
            "device cloud resume",
            None,
            "device.resume",
            ["item"],
            {"id": "item", "status": "resumed"},
            "phone minutes",
            (),
        ),
        (
            "device cloud reboot",
            None,
            "device.reboot",
            ["item"],
            {"id": "item", "status": "rebooted"},
            "phone minutes",
            (),
        ),
        (
            "number create",
            "phone_number",
            "phone_numbers.create",
            ["--country", "US", "--plan", "included_only"],
            {"id": "item", "status": "active", "phone_number": "+15550100"},
            "a cloud phone number",
            RENTAL,
        ),
        (
            "mailbox create",
            "mailbox",
            "mailboxes.create",
            ["--plan", "included_only"],
            {"id": "item", "status": "active", "address": "test@example.org"},
            "a cloud mailbox",
            RENTAL,
        ),
        (
            "number send",
            "phone_number",
            "item.send",
            ["item", "+15550100", "hello"],
            {"id": "item", "status": "sent"},
            "each SMS sent",
            (),
        ),
        (
            "proxy create",
            "proxy",
            "proxies.create",
            ["--country", "US", "--type", "dedicated_residential"],
            {"id": "item", "status": "active", "country": "US"},
            "a dedicated Connect proxy rental",
            ("included", "rent"),
        ),
        (
            "workspace files upload",
            "workspace",
            "workspace.upload_file",
            ["@file"],
            [{"id": "item", "status": "uploaded", "name": "asset"}],
            "workspace storage",
            (),
        ),
        (
            "workspace apps upload",
            "workspace",
            "workspace.upload_app",
            ["@file"],
            {
                "id": "item",
                "status": "uploaded",
                "name": "asset",
                "package": "example.app",
            },
            "workspace storage",
            (),
        ),
        (
            "number release",
            "phone_number",
            "item.release",
            ["item"],
            [{"id": "item", "status": "cancel_scheduled"}],
            None,
            (),
        ),
        (
            "mailbox release",
            "mailbox",
            "item.release",
            ["item"],
            [{"id": "item", "status": "cancel_scheduled"}],
            None,
            (),
        ),
        (
            "proxy release",
            "proxy",
            "item.release",
            ["item"],
            [{"id": "item", "status": "released"}],
            None,
            (),
        ),
        (
            "workspace files rm",
            "workspace",
            "workspace.delete_file",
            ["item"],
            [{"id": "item", "status": "deleted"}],
            None,
            (),
        ),
        (
            "workspace apps remove",
            "workspace",
            "workspace.delete_app",
            ["item"],
            [{"id": "item", "status": "deleted"}],
            None,
            (),
        ),
    ],
    ids=[
        "phone-create",
        "phone-resume",
        "phone-reboot",
        "number-create",
        "mailbox-create",
        "sms-send",
        "proxy-rent",
        "file-upload",
        "app-upload",
        "number-release",
        "mailbox-release",
        "proxy-release",
        "file-delete",
        "app-remove",
    ],
)
def test_mutation_contract(
    path, module, target, args, expected, charges, plans, monkeypatch, tmp_path
):
    asset = tmp_path / "app.apk"
    asset.touch()
    args = [str(asset) if arg == "@file" else arg for arg in args]
    number = create_autospec(CloudPhoneNumber, instance=True, spec_set=True)
    number.id, number.state, number.phone_number = "item", "active", "+15550100"
    number.release.return_value = "cancel_scheduled"
    mailbox = create_autospec(CloudMailbox, instance=True, spec_set=True)
    mailbox.id, mailbox.status, mailbox.address = "item", "active", "test@example.org"
    mailbox.release.return_value = "cancel_scheduled"
    proxy = create_autospec(CloudConnectProxy, instance=True, spec_set=True)
    proxy.id, proxy.status = "item", "active"
    proxy.release.return_value = None
    numbers = create_autospec(PhoneNumbers, instance=True, spec_set=True)
    numbers.create.return_value = numbers.connect.return_value = number
    mailboxes = create_autospec(Mailboxes, instance=True, spec_set=True)
    mailboxes.create.return_value = mailboxes.connect.return_value = mailbox
    proxies = create_autospec(Proxies, instance=True, spec_set=True)
    proxies.create.return_value = proxies.connect.return_value = proxy
    phone = NS(
        device_id="item",
        resume=AsyncMock(),
        reboot=AsyncMock(),
        info=lambda: NS(id="item", name="asset", state="running"),
    )
    run = NS(
        item={"phone_number": number, "mailbox": mailbox, "proxy": proxy}.get(module),
        device=phone,
        devices=NS(
            get_cloud=Mock(return_value=phone),
            create_cloud=AsyncMock(return_value=phone),
        ),
        phone_numbers=numbers,
        mailboxes=mailboxes,
        proxies=proxies,
        workspace=NS(
            upload_file=AsyncMock(return_value=NS(file_id="item", filename="asset")),
            upload_app=AsyncMock(
                return_value=NS(
                    resource_id="item", name="asset", identity=NS(app_id="example.app")
                )
            ),
            delete_file=AsyncMock(),
            delete_app=AsyncMock(),
        ),
    )
    namespace, method = target.split(".")
    operation = getattr(getattr(run, namespace), method)
    opened = []

    @asynccontextmanager
    async def session(**kwargs):
        opened.append(run)
        yield run

    if module is None:
        monkeypatch.setattr("mobilerun.cli.devices.base.device.open_client", session)
    else:
        commands = import_module(f"mobilerun.cli.{module}")
        monkeypatch.setattr(commands, "AsyncMobilerun", session)
        if plans:

            async def checkout(run, pending, **kwargs):
                result = await pending
                print("Complete payment")
                return result

            monkeypatch.setattr(commands, "checkout", checkout)

    command = cli
    for name in path.split():
        command = command.get_command(click.Context(command), name)
    runner = CliRunner()
    if charges:
        assert command.billing == Billing(
            charges, plans=plans, checkout=bool(plans) and module is not None
        )
        help_result = runner.invoke(cli, [*path.split(), "--help"])
        assert f"May incur charges: {charges}" in " ".join(help_result.stdout.split())
        assert help_result.stdout.count("--yes") == 1
        for flag, present in [
            ("--plan", bool(plans)),
            ("--payment-timeout", command.billing.checkout),
        ]:
            assert (flag in help_result.stdout) is present
        if plans and module != "proxy" and module is not None:
            bad_plan = runner.invoke(cli, [*path.split(), "--plan", "auto"])
            assert (
                bad_plan.exit_code == 2
                and "Invalid value for '--plan'" in bad_plan.stderr
            )
    else:
        assert not hasattr(command, "billing")

    interactive = False
    accepted = False
    monkeypatch.setattr(menu, "is_interactive", lambda: interactive)
    monkeypatch.setattr(safety, "can_prompt", lambda _: interactive)

    async def confirm(message, *, default):
        operation.assert_not_awaited()
        if charges:
            assert opened == []
        assert default is False
        assert message == (
            f"May be charged: {charges}. Continue?" if charges else "Continue?"
        )
        print(message)
        return accepted

    prompt = AsyncMock(side_effect=confirm)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    cli_args = [*path.split(), *args, "--json"]

    refused = runner.invoke(cli, cli_args, input="y\n")
    assert refused.exit_code == 1 and "pass --yes" in refused.stderr, refused.output
    assert not refused.stdout
    prompt.assert_not_awaited()
    operation.assert_not_awaited()
    if charges:
        assert opened == []

    bypassed = runner.invoke(cli, [*cli_args, "-y"])
    assert bypassed.exit_code == 0, bypassed.output
    assert json.loads(bypassed.stdout) == expected
    operation.assert_awaited_once()
    prompt.assert_not_awaited()
    if "--plan" in args:
        assert operation.await_args.kwargs["billing_preference"] == "included_only"
    elif target == "devices.create_cloud":
        operation.assert_awaited_once_with(
            keep=True,
            ready_timeout=300.0,
            device_type="android_cloud_phone",
            proxy={"connect": {"id": "px"}},
        )
    if target == "item.send":
        operation.assert_awaited_once_with("+15550100", "hello")
    elif target == "mailboxes.create":
        run.mailboxes.connect.assert_not_awaited()
    opened.clear()
    operation.reset_mock()

    interactive = True
    declined = runner.invoke(cli, cli_args)
    assert declined.exit_code == (1 if charges else 0), declined.output
    assert not declined.stdout
    assert "Continue?" in declined.stderr
    if not charges:
        assert "May be charged" not in declined.stderr
    prompt.assert_awaited_once()
    operation.assert_not_awaited()

    accepted = True
    confirmed = runner.invoke(cli, cli_args)
    assert confirmed.exit_code == 0, confirmed.output
    assert json.loads(confirmed.stdout) == expected
    assert "Continue?" in confirmed.stderr
    assert "private-value" not in confirmed.output
    if charges and plans and module:
        assert "Complete payment" in confirmed.stderr
    assert prompt.await_count == 2
    operation.assert_awaited_once()

    if path == "workspace apps upload":

        def display_path(label):
            print(f"Path prompt: {label}")
            return str(asset)

        path_prompt = Mock(side_effect=display_path)
        monkeypatch.setattr(menu, "text_prompt", path_prompt)
        missing_args = [*path.split(), "--yes", "--json"]
        operation.reset_mock()
        interactive = False
        missing = runner.invoke(cli, missing_args)
        assert missing.exit_code == 2 and "Missing argument 'APK'" in missing.stderr
        assert not missing.stdout
        path_prompt.assert_not_called()
        operation.assert_not_awaited()

        interactive = True
        supplied = runner.invoke(cli, missing_args)
        assert supplied.exit_code == 0, supplied.output
        assert "Path prompt: Apk" in supplied.stderr
        assert json.loads(supplied.stdout) == expected
        path_prompt.assert_called_once_with("Apk")
        operation.assert_awaited_once_with(str(asset))


def test_paid_can_skip_consent_for_an_unbilled_mode(monkeypatch):
    from mobilerun.cli.base import billing

    confirm = AsyncMock()
    monkeypatch.setattr(billing, "confirm_paid_action", confirm)

    @paid(Billing("cloud runs: task credits"), when=lambda ctx: not ctx.params["local"])
    @click.command()
    @click.option("--local", is_flag=True)
    def run(local, as_json):
        click.echo("local" if local else "cloud")

    runner = CliRunner()
    assert runner.invoke(run, ["--local"]).stdout.strip() == "local"
    confirm.assert_not_awaited()
    assert runner.invoke(run).stdout.strip() == "cloud"
    confirm.assert_awaited_once_with("cloud runs: task credits")


def test_billing_listing_includes_nested_plugin_commands(monkeypatch):
    @click.group("fake")
    def plugin():
        pass

    @plugin.group()
    def nested():
        pass

    @paid(Billing("fake storage"))
    @nested.command()
    def upload(as_json):
        pytest.fail("listing must not invoke the plugin command")

    monkeypatch.setattr(plugins, "discover", lambda group: {"fake": Mock()})
    monkeypatch.setattr(plugins, "load", lambda group, name: plugin)
    result = CliRunner().invoke(cli, ["billing", "commands", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert {
        "command": "fake nested upload",
        "charges": "fake storage",
        "plans": [],
        "checkout": False,
    } in rows
    assert {
        "command": "device cloud create",
        "charges": "phone minutes",
        "plans": list(PHONE),
        "checkout": False,
    } in rows


@pytest.mark.parametrize("kind", ["bind", "push"])
def test_device_mutation_consent(kind, monkeypatch, tmp_path):
    from mobilerun.cli.utils import approval

    operation = AsyncMock()
    item = NS(attach_to_cloud_phone=operation)
    device = NS(
        device_id="item",
        supports=lambda _: True,
        info=lambda: NS(backend="cloud"),
        push_file=operation,
    )
    run = NS(
        phone_numbers=NS(connect=AsyncMock(return_value=item)),
        workspace=NS(),
        devices=NS(),
    )

    @asynccontextmanager
    async def session(**kwargs):
        yield run

    monkeypatch.setattr("mobilerun.cli.phone_number.AsyncMobilerun", session)
    monkeypatch.setattr("mobilerun.cli.devices.base.device.open_client", session)
    monkeypatch.setattr(
        "mobilerun.cli.devices.base.device.connect_device",
        AsyncMock(return_value=device),
    )
    interactive = False
    accepted = False
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)
    prompt = AsyncMock(side_effect=lambda *a, **k: accepted)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    file = tmp_path / "file.txt"
    file.touch()
    args = (
        ["number", "bind", "number", "item", "--json"]
        if kind == "bind"
        else ["device", "file", "push", str(file), "--device", "item"]
    )
    runner = CliRunner()
    result = runner.invoke(cli, args)
    assert result.exit_code != 0 and "pass --yes" in result.output
    operation.assert_not_awaited()
    interactive = True
    result = runner.invoke(cli, args)
    assert result.exit_code != 0
    operation.assert_not_awaited()
    accepted = True
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    operation.assert_awaited_once()
    operation.reset_mock()
    interactive = False
    result = runner.invoke(cli, [*args, "--yes"])
    assert result.exit_code == 0, result.output
    operation.assert_awaited_once()
