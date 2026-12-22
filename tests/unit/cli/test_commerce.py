"""Resource pricing, checkout, selection and status at the CLI boundary."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, create_autospec

import click
import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    DeviceDescriptor,
    ProxyAlreadyConfigured,
    ProxyStatus,
)
from mobilerun_core.resources.mailbox import CloudMailbox, Mailboxes
from mobilerun_core.resources.phone_number import CloudPhoneNumber, PhoneNumbers
from mobilerun_sdk import AuthenticationError, PermissionDeniedError

import mobilerun.cli.mailbox as mailbox
import mobilerun.cli.phone_number as number
import mobilerun.cli.proxy as proxy
from mobilerun.cli.app import cli
from mobilerun.cli.base import choices, menu
from mobilerun.cli.devices.base import device, selection
from mobilerun.cli.utils import approval
from mobilerun.cli.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from tests.support.async_listing import listing_mock
from tests.support.devices import fake_device

PHONE_ID = "aa111111-1111-1111-1111-111111111111"


def use_run(monkeypatch, module, **namespaces):
    @asynccontextmanager
    async def owner(**kwargs):
        yield NS(**namespaces)

    monkeypatch.setattr(module, "AsyncMobilerun", owner)


async def finish_checkout(run, pending, **kwargs):
    return await pending


@pytest.fixture
def fake_number_client(monkeypatch):
    events = []

    @asynccontextmanager
    async def client(**kwargs):
        events.append("enter")
        try:
            yield object()
        finally:
            events.append("exit")

    monkeypatch.setattr(number, "AsyncMobilerun", client)
    monkeypatch.setattr(mailbox, "AsyncMobilerun", client)
    return events


@pytest.mark.parametrize(
    "group,module,name",
    [
        ("number", number, "PhoneNumber"),
        ("mailbox", mailbox, "Mailbox"),
    ],
)
def test_create_forwards_plan(monkeypatch, group, module, name, fake_number_client):
    if group == "number":
        item = create_autospec(CloudPhoneNumber, instance=True, spec_set=True)
        item.id, item.state, item.phone_number = "id", "active", "+15550100"
        account = create_autospec(PhoneNumbers, instance=True, spec_set=True)
        namespace = "phone_numbers"
    else:
        item = create_autospec(CloudMailbox, instance=True, spec_set=True)
        item.id, item.status, item.address = "id", "active", "test@example.org"
        account = create_autospec(Mailboxes, instance=True, spec_set=True)
        namespace = "mailboxes"
    account.create.return_value = item
    use_run(monkeypatch, module, **{namespace: account})
    monkeypatch.setattr(module, "checkout", finish_checkout)
    result = CliRunner().invoke(cli, [group, "create", "--yes", "--plan", "rent"])
    assert result.exit_code == 0, result.output
    account.create.assert_awaited_once_with(billing_preference="rent")


@pytest.mark.parametrize(
    "group,module,name,args",
    [
        ("number", number, "PhoneNumber", ["--country", "US"]),
        ("mailbox", mailbox, "Mailbox", []),
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_included_command(
    monkeypatch, group, module, name, args, as_json, fake_number_client
):
    available = AsyncMock(return_value=2)
    monkeypatch.setattr(module, "included_available", available)
    result = CliRunner().invoke(
        cli,
        [
            group,
            "included",
            *args,
            *(["--json"] if as_json else []),
        ],
    )
    assert result.exit_code == 0, result.output
    if as_json:
        assert json.loads(result.output)["remaining"] == 2
    else:
        assert "Included " in result.output and "2 remaining" in result.output
    assert available.await_count == 1
    if group == "number":
        assert available.await_args.args[1] == "US"


@pytest.mark.parametrize(
    "group,module,name,args",
    [
        ("number", number, "PhoneNumber", ["--country", "US"]),
        ("mailbox", mailbox, "Mailbox", []),
    ],
)
def test_included_zero_is_not_misrepresented(
    monkeypatch, group, module, name, args, fake_number_client
):
    monkeypatch.setattr(module, "included_available", AsyncMock(return_value=0))
    result = CliRunner().invoke(cli, [group, "included", *args])
    assert result.exit_code == 0
    assert "0 remaining" in result.output


@pytest.mark.parametrize("as_json", [False, True])
def test_number_included_without_country_lists_all_counts(
    monkeypatch, as_json, fake_number_client
):
    countries = [
        NS(country="us", name="United States", in_stock=True),
        NS(country="gb", name="United Kingdom", in_stock=False),
    ]
    monkeypatch.setattr(
        number,
        "_countries",
        AsyncMock(return_value=countries),
    )
    available = AsyncMock(side_effect=lambda run, country: {"us": 3, "gb": 0}[country])
    monkeypatch.setattr(number, "included_available", available)
    result = CliRunner().invoke(
        cli,
        [
            "number",
            "included",
            *(["--json"] if as_json else []),
        ],
    )
    assert result.exit_code == 0, result.output
    assert fake_number_client == ["enter", "exit"]
    if as_json:
        assert json.loads(result.output) == [
            {"country": "us", "remaining": 3},
            {"country": "gb", "remaining": 0},
        ]
    else:
        assert "United States" in result.output
        assert "us" in result.output and "3 remaining" in result.output
        assert "gb" in result.output and "0 remaining" in result.output


def test_number_create_picker_shows_included_counts_and_hides_out_of_stock(
    monkeypatch, fake_number_client
):
    countries = [
        NS(country="us", name="United States", in_stock=True),
        NS(country="gb", name="United Kingdom", in_stock=True),
        NS(country="fr", name="France", in_stock=False),
    ]
    monkeypatch.setattr(number, "is_interactive", lambda: True)
    monkeypatch.setattr(
        number,
        "_countries",
        AsyncMock(return_value=countries),
    )
    monkeypatch.setattr(
        number,
        "included_available",
        AsyncMock(side_effect=lambda run, country: {"us": 3, "gb": 0}[country]),
    )
    picker = AsyncMock(return_value=None)
    monkeypatch.setattr(number, "select_prompt", picker)
    result = CliRunner().invoke(cli, ["number", "create", "--yes"])
    assert result.exit_code != 0  # picker cancellation
    choices = picker.call_args.args[1]
    assert [choice.value for choice in choices] == ["us", "gb"]
    assert "United States" in choices[0].label and "3 included left" in choices[0].label
    assert "United Kingdom" in choices[1].label and "0 included" in choices[1].label


def test_country_label_falls_back_to_code():
    from mobilerun.cli.base.choices import country_label

    assert country_label("ZZ", "New Country") == "New Country (ZZ)"
    assert country_label("ZZ", "") == "ZZ"


def test_proxy_countries_displays_api_names(monkeypatch):
    @asynccontextmanager
    async def owner():
        yield NS(
            proxies=NS(
                countries=AsyncMock(
                    return_value=[
                        NS(code="zz", name="New Country", proxy_types=["mobile"])
                    ]
                )
            )
        )

    monkeypatch.setattr(proxy, "AsyncMobilerun", owner)
    result = CliRunner().invoke(proxy.proxy, ["countries", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [
        {"country": "zz", "name": "New Country", "types": ["mobile"]}
    ]


@pytest.mark.parametrize("command", ["included", "create"])
def test_country_capacity_partial_failure(monkeypatch, command, fake_number_client):
    countries = [
        NS(country=c, name=n, in_stock=True)
        for c, n in [("us", "United States"), ("gb", "United Kingdom")]
    ]
    monkeypatch.setattr(
        number,
        "_countries",
        AsyncMock(return_value=countries),
    )

    async def capacity(run, country):
        if country == "gb":
            raise RuntimeError("internal detail")
        return 3

    monkeypatch.setattr(number, "included_available", capacity)
    picker = AsyncMock(return_value="gb")
    monkeypatch.setattr(number, "is_interactive", lambda: True)
    monkeypatch.setattr(number, "select_prompt", picker)
    created = []
    if command == "create":

        async def purchase(**kwargs):
            created.append(kwargs)
            return NS(id="n1", state="active", phone_number="+1555")

        @asynccontextmanager
        async def owner():
            fake_number_client.append("enter")
            try:
                yield NS(phone_numbers=NS(create=purchase))
            finally:
                fake_number_client.append("exit")

        monkeypatch.setattr(number, "AsyncMobilerun", owner)
        monkeypatch.setattr(number, "checkout", finish_checkout)
    args = ["number", command] + (
        ["--json"] if command == "included" else ["--plan", "rent", "--yes"]
    )
    result = CliRunner().invoke(cli, args)
    assert fake_number_client[:2] == ["enter", "exit"]
    assert "gb" in result.stderr and "internal detail" not in result.stderr
    if command == "included":
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == [
            {"country": "us", "remaining": 3},
            {"country": "gb", "remaining": None},
        ]
    else:
        assert result.exit_code == 0, result.output
        assert (
            created[0]["country"] == "GB" and created[0]["billing_preference"] == "rent"
        )
        choices = picker.call_args.args[1]
        assert (
            choices[1].value == "gb"
            and "included count unavailable" in choices[1].label
        )


@pytest.mark.parametrize(
    "command,error,status",
    [("included", AuthenticationError, 401), ("create", PermissionDeniedError, 403)],
    ids=["included-authentication", "create-permissions"],
)
def test_country_capacity_auth_error_is_not_swallowed(
    monkeypatch, command, error, status, fake_number_client
):
    countries = [NS(country="us", name="United States", in_stock=True)]
    monkeypatch.setattr(
        number,
        "_countries",
        AsyncMock(return_value=countries),
    )
    response = httpx.Response(
        status, request=httpx.Request("GET", "https://example.test")
    )
    monkeypatch.setattr(
        number,
        "included_available",
        AsyncMock(
            side_effect=error(
                "authentication or permission denied", response=response, body=None
            )
        ),
    )
    monkeypatch.setattr(number, "is_interactive", lambda: True)
    picker = AsyncMock()
    monkeypatch.setattr(number, "select_prompt", picker)
    args = [command, "--yes"] if command == "create" else [command]
    result = CliRunner().invoke(number.number, args)
    assert fake_number_client == ["enter", "exit"]
    assert result.exit_code != 0
    assert f"HTTP {status}" in result.stderr
    assert "authentication" in result.stderr or "permission" in result.stderr
    picker.assert_not_called()
    assert "unavailable for" not in result.stderr


@pytest.mark.parametrize("command", ["included", "create"])
def test_empty_country_inventory(monkeypatch, command, fake_number_client):
    monkeypatch.setattr(
        number,
        "_countries",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(number, "is_interactive", lambda: True)
    args = [command, "--json" if command == "included" else "--yes"]
    result = CliRunner().invoke(number.number, args)
    if command == "included":
        assert result.exit_code == 0 and json.loads(result.stdout) == []
    else:
        assert "No phone number countries" in result.output


def test_country_capacity_concurrency_is_bounded_and_client_reused(
    monkeypatch, fake_number_client
):
    countries = [NS(country=str(i), name=str(i), in_stock=True) for i in range(5)]
    monkeypatch.setattr(
        number,
        "_countries",
        AsyncMock(return_value=countries),
    )
    monkeypatch.setattr(
        number,
        "get_settings",
        lambda: NS(MOBILERUN_CLOUD_NUMBER_CAPACITY_CONCURRENCY=2),
    )
    active = 0
    peak = 0
    clients = []

    async def capacity(client, country):
        nonlocal active, peak
        clients.append(client)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return 1

    monkeypatch.setattr(number, "included_available", capacity)
    result = CliRunner().invoke(number.number, ["included", "--json"])
    assert result.exit_code == 0, result.output
    assert peak == 2 and len({id(client) for client in clients}) == 1


def test_resource_picker_status_and_order(monkeypatch):
    async def mailboxes():
        yield NS(id="m1", address="a", status="failed")
        yield NS(id="m2", address="b", status="active")

    async def numbers():
        yield NS(id="n1", phone_number="1", state="failed")
        yield NS(id="n2", phone_number="2", state="active")

    async def listing():
        yield NS(id="p1", country="us", status="inactive", type="mobile")
        yield NS(id="p2", country="gb", status="active", type="residential")

    @asynccontextmanager
    async def owner(**kwargs):
        yield NS(
            mailboxes=NS(list=mailboxes),
            phone_numbers=NS(list=numbers),
            proxies=NS(list=listing),
        )

    monkeypatch.setattr(choices, "open_client", owner)
    ctx = click.Context(click.Command("test"))
    proxy_choices = choices.proxies(ctx)
    mailbox_choices = choices.mailboxes(ctx)
    for result, ids, status in [
        (mailbox_choices, ["m2", "m1"], "failed"),
        (choices.numbers(ctx), ["n2", "n1"], "failed"),
        (proxy_choices, ["p2", "p1"], "inactive"),
    ]:
        assert [item.value for item in result] == ids
        assert status in (result[1].hint or result[1].label)
    assert "residential" in proxy_choices[0].hint
    assert [item.label for item in mailbox_choices] == ["b", "a"]


@pytest.fixture
def proxy_phone(fake_cloud_login, monkeypatch):
    phone = fake_device()
    closed = AsyncMock()
    write = AsyncMock()
    attempt = Mock()
    prompt = AsyncMock()

    @asynccontextmanager
    async def owner(**kwargs):
        async def connect(identifier=None, *, backend):
            assert identifier == PHONE_ID and backend == "cloud"
            return phone

        async def set_proxy(value, *, replace):
            attempt(value, replace=replace)
            if not replace and state.occupied:
                raise ProxyAlreadyConfigured("occupied")
            await write(value, replace=replace)

        monkeypatch.setattr(phone, "set_proxy", set_proxy)
        try:
            yield NS(
                connect=connect,
                devices=NS(list_cloud=state.list_cloud),
                proxies=NS(
                    list=state.proxies_list,
                    connect=AsyncMock(side_effect=lambda value: NS(id=value)),
                ),
            )
        finally:
            await closed(PHONE_ID)

    state = NS(
        occupied=False,
        closed=closed,
        write=write,
        attempt=attempt,
        prompt=prompt,
        list_cloud=AsyncMock(),
        proxies_list=listing_mock(),
        core_prompt=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(selection, "AsyncMobilerun", owner)
    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    monkeypatch.setattr(phone, "device_id", PHONE_ID)
    monkeypatch.setattr(proxy, "confirm_prompt_async", prompt)
    monkeypatch.setattr(approval, "confirm_prompt_async", state.core_prompt)
    monkeypatch.setattr(
        phone,
        "proxy_status",
        AsyncMock(return_value=ProxyStatus(True, "socks5", "proxy")),
    )
    return state


@pytest.mark.parametrize("tty", [False, True], ids=["no-tty", "terminal"])
def test_proxy_conflict_yes_is_not_force(monkeypatch, proxy_phone, tty):
    monkeypatch.setattr(menu, "is_interactive", lambda: tty)
    proxy_phone.occupied = True
    proxy_phone.prompt.return_value = False
    result = CliRunner().invoke(proxy.proxy, ["bind", "proxy", PHONE_ID, "--yes"])
    assert result.exit_code == (0 if tty else 1), result.output
    assert ("Cancelled." if tty else "--force") in result.stderr
    proxy_phone.attempt.assert_called_once_with(NS(id="proxy"), replace=False)
    proxy_phone.write.assert_not_awaited()
    proxy_phone.core_prompt.assert_not_awaited()
    assert proxy_phone.prompt.await_count == int(tty)
    proxy_phone.closed.assert_awaited_once_with(PHONE_ID)


def test_proxy_bind_picks_device_and_reports_progress(monkeypatch, proxy_phone):
    monkeypatch.setattr(device, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    proxy_phone.list_cloud.return_value = [
        DeviceDescriptor(PHONE_ID, "cloud", name="Phone")
    ]
    seen = []

    proxy_phone.proxies_list.return_value = [
        NS(id="proxy", status="active", country="US")
    ]

    async def select(label, choices):
        seen.append((label, [item.value for item in choices]))
        return choices[0].value

    monkeypatch.setattr(pickers, "select_prompt_async", select)
    result = CliRunner().invoke(proxy.proxy, ["bind", "--yes"])
    assert result.exit_code == 0, result.output
    assert seen == [("proxy ID", ["proxy", "__manual__"])]
    assert "Binding proxy" in result.stderr
    assert f"✓ Bound proxy proxy to {PHONE_ID}" in result.stdout
    proxy_phone.write.assert_awaited_once_with(NS(id="proxy"), replace=False)
    proxy_phone.prompt.assert_not_awaited()
    proxy_phone.closed.assert_awaited_once_with(PHONE_ID)


@pytest.mark.parametrize("approved", [True, False])
def test_proxy_bind_conflict_confirmation_or_clean_cancellation(
    monkeypatch, proxy_phone, approved
):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    proxy_phone.occupied = True

    async def approve(message, *, default):
        proxy_phone.write.assert_not_awaited()
        assert default is False
        return approved

    proxy_phone.prompt.side_effect = approve
    result = CliRunner().invoke(proxy.proxy, ["bind", "proxy", PHONE_ID])
    assert result.exit_code == 0, result.output
    proxy_phone.prompt.assert_awaited_once()
    proxy_phone.core_prompt.assert_awaited_once()
    if approved:
        proxy_phone.write.assert_awaited_once_with(NS(id="proxy"), replace=True)
    else:
        assert "Cancelled.\n" in result.stderr
        assert not result.stdout
        proxy_phone.write.assert_not_awaited()
    proxy_phone.closed.assert_awaited_once_with(PHONE_ID)


def test_proxy_bind_force_replaces_unattended_without_confirmation(
    monkeypatch, proxy_phone
):
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    proxy_phone.occupied = True
    runner = CliRunner()
    args = ["bind", "proxy", PHONE_ID, "--force", "--yes", "--json"]

    approved = runner.invoke(proxy.proxy, args)
    assert approved.exit_code == 0, approved.output
    assert json.loads(approved.stdout) == {
        "id": "proxy",
        "status": "connected",
        "device_id": PHONE_ID,
    }
    assert "Binding proxy" in approved.stderr
    proxy_phone.write.assert_awaited_once_with(NS(id="proxy"), replace=True)
    proxy_phone.prompt.assert_not_awaited()


@pytest.mark.parametrize(
    "module,group,namespace,contact,fields",
    [
        (
            number,
            "number",
            "phone_numbers",
            "+123",
            {"phone_number": "+123", "device_id": "d1"},
        ),
        (
            mailbox,
            "mailbox",
            "mailboxes",
            "a@example.com",
            {"address": "a@example.com"},
        ),
    ],
    ids=["number", "mailbox"],
)
def test_status_shows_contact_but_code_timeout_does_not(
    monkeypatch, module, group, namespace, contact, fields
):
    expected = {"id": "r1", "status": "active", **fields}
    if group == "number":
        item = create_autospec(CloudPhoneNumber, instance=True, spec_set=True)
        item.state = "active"
        wait = item.wait_for_code
        account = create_autospec(PhoneNumbers, instance=True, spec_set=True)
    else:
        item = create_autospec(CloudMailbox, instance=True, spec_set=True)
        item.status = "active"
        wait = item.wait_for_otp
        account = create_autospec(Mailboxes, instance=True, spec_set=True)
    item.id = "r1"
    for key, value in fields.items():
        setattr(item, key, value)
    wait.side_effect = TimeoutError()
    account.connect.return_value = item
    use_run(monkeypatch, module, **{namespace: account})
    runner = CliRunner()
    status = runner.invoke(cli, [group, "status", "r1", "--json"])
    assert status.exit_code == 0, status.output
    assert json.loads(status.stdout) == expected
    expired = runner.invoke(
        cli, [group, "code", "r1", "--timeout", "2", "--sender", "example"]
    )
    assert expired.exit_code == 1 and not expired.stdout
    assert (
        "r1" in expired.stderr
        and "--timeout" in expired.stderr
        and "2s" in expired.stderr
    )
    assert contact not in expired.output
    wait.assert_awaited_once_with(sender="example", timeout=2)
