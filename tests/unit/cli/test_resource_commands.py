"""CLI contracts for mailbox, phone number and proxy resources."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, create_autospec

import click
import pytest
from click.testing import CliRunner
from mobilerun_core.resources.mailbox import CloudMailbox, Mailboxes
from mobilerun_core.resources.phone_number import CloudPhoneNumber, PhoneNumbers

import mobilerun.cli.mailbox as mailbox_commands
import mobilerun.cli.phone_number as number_commands
from mobilerun.cli.app import cli


@pytest.mark.parametrize("group", ["mailbox", "proxy", "webhook"])
def test_logged_out_resource_lists_show_login_hint(monkeypatch, tmp_path, group):
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.delenv("MOBILERUN_CLOUD_API_KEY", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    result = CliRunner().invoke(cli, [group, "list"])
    assert result.exit_code != 0
    assert "mobilerun account login" in result.output
    assert "unexpected failure" not in result.output


@pytest.fixture
def resources(monkeypatch, group):
    if group == "mailbox":
        item = create_autospec(CloudMailbox, instance=True, spec_set=True)
        item.status, item.address = "active", None
        wait = item.wait_for_otp
        namespace = create_autospec(Mailboxes, instance=True, spec_set=True)
        run = NS(mailboxes=namespace)
        commands = mailbox_commands
    else:
        item = create_autospec(CloudPhoneNumber, instance=True, spec_set=True)
        item.state, item.phone_number = "active", None
        wait = item.wait_for_code
        namespace = create_autospec(PhoneNumbers, instance=True, spec_set=True)
        run = NS(phone_numbers=namespace)
        commands = number_commands
    item.id = "resource-id"
    wait.return_value = "012345"
    namespace.create.return_value = namespace.connect.return_value = item

    @asynccontextmanager
    async def open_run():
        yield run

    monkeypatch.setattr(commands, "AsyncMobilerun", open_run)

    async def checkout(run, pending, **kwargs):
        return await pending

    monkeypatch.setattr(commands, "checkout", checkout)
    return namespace, wait


@pytest.mark.parametrize("group", ["number", "mailbox"])
def test_cli_create_without_billing(resources, group):
    namespace, _ = resources
    result = CliRunner().invoke(cli, [group, "create", "--yes"])
    assert result.exit_code == 0, result.output
    assert f"Created {group} resource-id" in result.stdout
    if group == "mailbox":
        assert "billing_preference" not in namespace.create.await_args.kwargs


@pytest.mark.parametrize("group", ["number", "mailbox"])
def test_codes_are_only_explicit_cli_output(resources, group):
    namespace, wait = resources
    result = CliRunner().invoke(
        cli, [group, "code", "resource-id", "--sender", "Example"]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "012345"
    assert "Waiting" in result.stderr
    namespace.connect.assert_awaited_once_with("resource-id")
    wait.assert_awaited_once_with(sender="Example", timeout=60)


@pytest.fixture
def cloud(monkeypatch):
    item = NS(attach_to_cloud_phone=AsyncMock(), detach=AsyncMock(return_value=True))
    connect = AsyncMock(return_value=item)

    @asynccontextmanager
    async def open_run():
        yield NS(phone_numbers=NS(connect=connect))

    monkeypatch.setattr(number_commands, "AsyncMobilerun", open_run)
    return NS(item=item, connect=connect)


def test_bind_passes_ids_and_outputs_json(cloud):
    result = CliRunner().invoke(
        cli, ["number", "bind", "num-1", "dev-1", "--json", "--yes"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "id": "num-1",
        "status": "bound",
        "number_id": "num-1",
        "device_id": "dev-1",
    }
    cloud.connect.assert_awaited_once_with("num-1")
    cloud.item.attach_to_cloud_phone.assert_awaited_once_with("dev-1")


def test_unsupported_device_fails_cleanly(cloud):
    from mobilerun_core.errors.resources import ResourceBindError

    cloud.item.attach_to_cloud_phone.side_effect = ResourceBindError(
        "does not support cloud telephony"
    )
    result = CliRunner().invoke(cli, ["number", "bind", "num-1", "dev-1", "--yes"])
    assert result.exit_code == 1
    assert "does not support cloud telephony" in result.output
    assert "Traceback" not in result.output


def test_bind_rejects_existing_device_binding(cloud):
    from mobilerun_core.errors.resources import ResourceBindError

    cloud.item.attach_to_cloud_phone.side_effect = ResourceBindError(
        "already has a number"
    )
    result = CliRunner().invoke(cli, ["number", "bind", "num-1", "dev-1", "--yes"])
    assert result.exit_code == 1
    assert "already has" in result.output


def test_unbind_resolves_number_and_outputs_json(cloud):
    result = CliRunner().invoke(cli, ["number", "unbind", "num-1", "--json", "--yes"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == [{"id": "num-1", "status": "unbound"}]
    cloud.connect.assert_awaited_once_with("num-1")
    cloud.item.detach.assert_awaited_once()


def test_unbind_unbound_number_reports_error(cloud):
    cloud.item.detach.return_value = False
    result = CliRunner().invoke(cli, ["number", "unbind", "num-1", "--yes"])
    assert result.exit_code == 1
    assert "not bound" in result.output


def test_unbind_does_not_remove_another_numbers_link(cloud):
    from mobilerun_core.errors.resources import ResourceBindError

    cloud.item.detach.side_effect = ResourceBindError("number mismatch")
    result = CliRunner().invoke(cli, ["number", "unbind", "num-1", "--yes"])
    assert result.exit_code == 1


def test_commands_are_in_number_menu():
    with click.Context(number_commands.number) as ctx:
        names = {choice.value for choice in number_commands.number.menu_choices(ctx)}
    assert {"bind", "unbind"} <= names


def test_proxy_create_omits_credentials(monkeypatch):
    import mobilerun.cli.proxy as commands

    item = NS(id="new", country="DE", status="active", password="never-print")
    create = AsyncMock(return_value=item)

    @asynccontextmanager
    async def open_run():
        yield NS(proxies=NS(create=create))

    async def checkout(run, pending, **kwargs):
        return await pending

    monkeypatch.setattr(commands, "AsyncMobilerun", open_run)
    monkeypatch.setattr(commands, "checkout", checkout)
    result = CliRunner().invoke(
        cli, ["proxy", "create", "--country", "DE", "--type", "mobile", "--yes"]
    )
    assert result.exit_code == 0, result.output
    assert result.output == "✓ Bought proxy new (DE)\n"
    assert "never-print" not in result.output
    create.assert_awaited_once_with(country="de", type="mobile")
