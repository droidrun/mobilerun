"""CLI contracts for mailbox, phone number and proxy resources."""

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import ANY, AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner

import mobilerun.cli.mailbox as mailbox_commands
import mobilerun.cli.phone_number as number_commands
from mobilerun.cli.app import cli
from mobilerun.errors.cloud import PurchaseInProgress
from mobilerun.models.checkout import Checkout
from tests.support.cloud import REQUEST_DEFAULTS


@pytest.fixture
def fake_resource_retrieval(monkeypatch):
    data = NS(
        id="resource-id",
        phone_number=None,
        address=None,
        state="active",
        status="active",
    )
    monkeypatch.setattr(
        number_commands.Numbers, "retrieve", AsyncMock(return_value=NS(data=data))
    )
    monkeypatch.setattr(
        mailbox_commands.Mailboxes,
        "retrieve",
        AsyncMock(return_value=NS(data=data)),
    )


def test_cli_number_create_without_billing(monkeypatch, fake_resource_retrieval):
    create = AsyncMock(return_value=NS(data=NS(number_id="resource-id")))
    monkeypatch.setattr(number_commands.Numbers, "create", create)
    result = CliRunner().invoke(cli, ["number", "create", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Created number resource-id" in result.stdout
    assert create.await_args.kwargs["billing_preference"] is None
    assert create.await_args.kwargs["payment_timeout"] == 600
    assert create.await_args.kwargs["on_checkout"] is not None
    assert "country" not in create.await_args.kwargs


def test_cli_mailbox_create_without_billing(monkeypatch, fake_resource_retrieval):
    buy = AsyncMock(return_value="resource-id")
    monkeypatch.setattr(mailbox_commands, "_buy_mailbox", buy)
    result = CliRunner().invoke(cli, ["mailbox", "create", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Created mailbox resource-id" in result.stdout
    buy.assert_awaited_once_with(None, 600)


def test_cli_number_create_reopens_a_pending_checkout(
    monkeypatch, fake_resource_retrieval
):
    opened = []
    pending = PurchaseInProgress(
        "pending-id",
        Checkout("https://pay.example", None, "phone number", "pending-id"),
    )
    monkeypatch.setattr(
        number_commands.Numbers, "create", AsyncMock(side_effect=pending)
    )
    monkeypatch.setattr(number_commands.presentation, "browser_checkout", opened.append)
    wait = AsyncMock()
    monkeypatch.setattr(number_commands.PaymentFlow, "wait_until_active", wait)
    result = CliRunner().invoke(cli, ["number", "create", "--yes"])
    assert result.exit_code == 0, result.output
    assert [item.url for item in opened] == ["https://pay.example"]
    wait.assert_awaited_once_with(timeout=600)
    assert "Created number pending-id" in result.stdout


@pytest.mark.parametrize(
    "group,resource,method",
    [
        ("number", number_commands.Numbers, "delete"),
        ("mailbox", mailbox_commands.Mailboxes, "delete"),
    ],
)
def test_cli_list_and_release(monkeypatch, group, resource, method):
    module = (
        number_commands.Numbers if group == "number" else mailbox_commands.Mailboxes
    )
    item = NS(
        id="resource-id",
        address=None,
        status="active",
        phone_number=None,
        country_code=None,
        state="active",
    )
    monkeypatch.setattr(module, "list", AsyncMock(return_value=[item]))
    release = AsyncMock(
        return_value=NS(data=NS(state="cancel_scheduled", status="cancel_scheduled"))
    )
    monkeypatch.setattr(resource, method, release)
    assert "resource-id" in CliRunner().invoke(cli, [group, "list"]).output
    assert (
        CliRunner().invoke(cli, [group, "release", "resource-id", "--yes"]).exit_code
        == 0
    )
    release.assert_awaited_once()


def test_number_code_is_only_explicit_cli_output(monkeypatch):
    wait = AsyncMock(return_value="012345")
    monkeypatch.setattr(number_commands, "cloud_client", lambda: nullcontext(object()))
    monkeypatch.setattr(number_commands, "wait_for_code", wait)
    result = CliRunner().invoke(
        cli, ["number", "code", "resource-id", "--sender", "Example"]
    )
    assert result.exit_code == 0
    assert result.stdout.strip() == "012345"
    assert "Waiting" in result.stderr
    wait.assert_awaited_once_with(ANY, sender="Example", timeout=60)


def test_mailbox_code_is_only_explicit_cli_output(monkeypatch):
    wait = AsyncMock(return_value="012345")
    monkeypatch.setattr(mailbox_commands.Mailboxes, "wait_for_otp", wait)
    result = CliRunner().invoke(
        cli, ["mailbox", "code", "resource-id", "--sender", "Example"]
    )
    assert result.exit_code == 0
    assert result.stdout.strip() == "012345"
    assert "Waiting" in result.stderr
    wait.assert_awaited_once_with("resource-id", "Example", 60)


def test_mailbox_code_timeout_is_a_clean_cli_error(monkeypatch):
    monkeypatch.setattr(
        mailbox_commands.Mailboxes, "wait_for_otp", AsyncMock(side_effect=TimeoutError)
    )
    result = CliRunner().invoke(cli, ["mailbox", "code", "resource-id"])
    assert result.exit_code == 1
    assert "Could not read an email verification code" in result.output


@pytest.mark.parametrize("group", ["number", "mailbox"])
def test_create_rejects_removed_billing_option(group):
    args = [group, "create", "--yes", "--billing", "paid"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2
    assert "No such option" in result.output


@pytest.mark.parametrize("group", ["mailbox", "number"])
def test_included_creation_prompts_about_included_capacity(
    monkeypatch, group, fake_resource_retrieval
):
    from mobilerun.cli.base import menu, safety

    create = AsyncMock(return_value=NS(data=NS(number_id="resource-id")))
    buy = AsyncMock(return_value="resource-id")
    monkeypatch.setattr(number_commands.Numbers, "create", create)
    monkeypatch.setattr(mailbox_commands, "_buy_mailbox", buy)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(safety, "can_prompt", lambda _: True)
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    args = ["--country", "US"] if group == "number" else []
    result = CliRunner().invoke(
        cli, [group, "create", "--plan", "included_only", *args]
    )
    assert result.exit_code == 0
    prompt.assert_awaited_once()
    assert "uses only your plan's included allowance" in prompt.await_args.args[0]
    if group == "number":
        assert create.await_args.kwargs["billing_preference"] == "included_only"
    else:
        buy.assert_awaited_once_with("included_only", 600)


@pytest.fixture
def cloud(monkeypatch):
    from mobilerun_core.domains import CloudDevices

    def no_device(*args, **kwargs):
        pytest.fail("binding commands must not open or manage a phone")

    monkeypatch.setattr(CloudDevices, "get", no_device)

    client = AsyncMock()
    client.__aenter__.return_value = client
    owner = Mock(return_value=client)
    monkeypatch.setattr(number_commands, "cloud_client", owner)
    capabilities = AsyncMock(return_value=NS(capabilities=NS(telephony=True)))
    bind = AsyncMock(return_value=NS(binding=None))
    current = AsyncMock(return_value=NS(binding=None))
    unbind = AsyncMock()
    retrieve = AsyncMock(return_value=NS(data=NS(device_binding=NS(device_id="dev-1"))))
    client.devices.retrieve_capabilities = capabilities
    client.devices.number = NS(bind=bind, retrieve=current, unbind=unbind)
    client.numbers = NS(retrieve=retrieve)
    return NS(
        client=client,
        owner=owner,
        capabilities=capabilities,
        bind=bind,
        current=current,
        unbind=unbind,
        retrieve=retrieve,
    )


def test_bind_passes_ids_and_outputs_json(cloud):
    result = CliRunner().invoke(cli, ["number", "bind", "num-1", "dev-1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "id": "num-1",
        "status": "bound",
        "number_id": "num-1",
        "device_id": "dev-1",
    }
    cloud.owner.assert_called_once_with()
    cloud.capabilities.assert_awaited_once_with("dev-1")
    cloud.bind.assert_awaited_once_with("dev-1", number_id="num-1")
    cloud.unbind.assert_not_awaited()


def test_unsupported_device_fails_cleanly(cloud):
    cloud.capabilities.return_value.capabilities.telephony = False
    result = CliRunner().invoke(cli, ["number", "bind", "num-1", "dev-1"])
    assert result.exit_code == 1
    assert "does not support cloud telephony" in result.output
    assert "Traceback" not in result.output
    cloud.bind.assert_not_awaited()


def test_bind_rejects_existing_device_binding(cloud):
    cloud.current.return_value.binding = NS(number_id="other")
    result = CliRunner().invoke(cli, ["number", "bind", "num-1", "dev-1"])
    assert result.exit_code == 1
    assert "already has" in result.output
    cloud.bind.assert_not_awaited()


def test_unbind_resolves_number_and_outputs_json(cloud):
    cloud.current.return_value.binding = NS(number_id="num-1")
    result = CliRunner().invoke(
        cli,
        ["number", "unbind", "num-1", "--json", "--yes"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == [{"id": "num-1", "status": "unbound"}]
    cloud.retrieve.assert_awaited_once_with("num-1", **REQUEST_DEFAULTS)
    cloud.owner.assert_called_once_with()
    cloud.unbind.assert_awaited_once_with("dev-1")
    cloud.current.assert_awaited_once_with("dev-1")


def test_unbind_unbound_number_reports_error(cloud):
    cloud.retrieve.return_value.data.device_binding = None
    result = CliRunner().invoke(cli, ["number", "unbind", "num-1", "--yes"])
    assert result.exit_code == 1
    assert "not bound" in result.output
    cloud.unbind.assert_not_awaited()


def test_unbind_does_not_remove_another_numbers_link(cloud):
    cloud.current.return_value.binding = NS(number_id="other")
    result = CliRunner().invoke(cli, ["number", "unbind", "num-1", "--yes"])
    assert result.exit_code == 1
    cloud.unbind.assert_not_awaited()


def test_commands_are_in_number_menu():
    with click.Context(number_commands.number) as ctx:
        names = {choice.value for choice in number_commands.number.menu_choices(ctx)}
    assert {"bind", "unbind"} <= names


def test_proxy_list_paginates_and_status_omits_password(monkeypatch):
    from mobilerun.clients.cloud.resources import proxies

    listing = AsyncMock(
        side_effect=[
            NS(
                items=[
                    NS(
                        id="one",
                        name="One",
                        country=None,
                        status=None,
                        type=None,
                        billing_mode=None,
                    )
                ],
                pagination=NS(has_next=True),
            ),
            NS(
                items=[
                    NS(
                        id="two",
                        name="Two",
                        country=None,
                        status=None,
                        type=None,
                        billing_mode=None,
                    )
                ],
                pagination=NS(has_next=False),
            ),
        ]
    )
    monkeypatch.setattr(proxies.Proxies, "list", listing)
    monkeypatch.setattr(
        proxies.Proxies,
        "retrieve",
        AsyncMock(
            return_value=NS(
                id="one",
                name="One",
                status="active",
                country=None,
                type=None,
                billing_mode=None,
                password="never-print",
            )
        ),
    )
    result = CliRunner().invoke(cli, ["proxy", "list"])
    assert result.exit_code == 0
    assert [line.rstrip() for line in result.output.splitlines()] == [
        "Proxies · 2",
        "",
        "one        ○ unknown",
        "two        ○ unknown",
    ]
    listing.assert_awaited_with(page=2, page_size=100, included_only=False)
    result = CliRunner().invoke(cli, ["proxy", "status", "one"])
    assert result.exit_code == 0
    assert "one" in result.output and "● active" in result.output
    assert "never-print" not in result.output


def test_proxy_create_omits_credentials(monkeypatch):
    from mobilerun.clients.cloud.resources import proxies

    buy = AsyncMock(
        return_value=NS(
            id="new",
            name="New",
            country="DE",
            status="active",
            type="residential",
            billing_mode="paid",
            password="never-print",
        )
    )
    monkeypatch.setattr(proxies.Proxies, "buy", buy)
    result = CliRunner().invoke(cli, ["proxy", "create", "--country", "DE", "--yes"])
    assert result.exit_code == 0
    assert result.output == "✓ Bought proxy new (DE)\n"
    buy.assert_awaited_once_with(
        "de",
        type="residential",
        checkout="browser",
        payment_timeout=600,
    )


def _pending_number(monkeypatch, checkout):
    monkeypatch.setattr(
        number_commands.Numbers,
        "create",
        AsyncMock(side_effect=PurchaseInProgress("pending", checkout)),
    )
    delete = AsyncMock()
    monkeypatch.setattr(number_commands.Numbers, "delete", delete)
    return delete


def test_buy_number_pending_checkout_uses_existing_id(monkeypatch):
    delete = _pending_number(monkeypatch, None)
    retrieve = AsyncMock(
        side_effect=[
            NS(data=NS(state="awaiting_payment", checkout_url="https://checkout.test")),
            NS(data=NS(state="active", checkout_url=None)),
        ]
    )
    monkeypatch.setattr(number_commands.Numbers, "retrieve", retrieve)
    opened = []
    monkeypatch.setattr(number_commands.presentation, "browser_checkout", opened.append)
    assert asyncio.run(number_commands._buy_number(None, None, 600)) == "pending"
    assert [item.url for item in opened] == ["https://checkout.test"]
    assert [call.args for call in retrieve.await_args_list] == [
        ("pending",),
        ("pending",),
    ]
    number_commands.Numbers.create.assert_awaited_once()
    delete.assert_not_awaited()


def test_buy_number_checkout_timeout_keeps_the_pending_number(monkeypatch):
    checkout = Checkout("https://checkout.test", None, "phone number", "pending")
    delete = _pending_number(monkeypatch, checkout)

    async def slow(_checkout):
        await asyncio.sleep(1)

    monkeypatch.setattr(number_commands.presentation, "browser_checkout", slow)
    with pytest.raises(TimeoutError):
        asyncio.run(number_commands._buy_number("us", "included", 0.001))
    delete.assert_not_awaited()


def test_buy_number_cancelled_checkout_keeps_the_pending_number(monkeypatch):
    checkout = Checkout("https://checkout.test", None, "phone number", "pending")
    delete = _pending_number(monkeypatch, checkout)
    callback = AsyncMock(side_effect=asyncio.CancelledError())
    monkeypatch.setattr(number_commands.presentation, "browser_checkout", callback)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(number_commands._buy_number(None, None, 600))
    delete.assert_not_awaited()
