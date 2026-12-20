"""Resource pricing, checkout, selection and status at the CLI boundary."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    ConnectProxyRef,
    DeviceInfo,
    ProxyAlreadyConfigured,
    ProxyStatus,
)

import mobilerun.cli.mailbox as mailbox
import mobilerun.cli.phone_number as number
import mobilerun.cli.proxy as proxy
from mobilerun.cli.app import cli
from mobilerun.cli.base import choices, menu, safety
from mobilerun.cli.devices.base import device
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from mobilerun.errors import CloudAuthenticationError, CloudPermissionDenied
from tests.support.devices import fake_device

PHONE_ID = "aa111111-1111-1111-1111-111111111111"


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

    monkeypatch.setattr(number, "cloud_client", client)
    return events


def test_number_create_forwards_plan(monkeypatch, fake_number_client):
    create = AsyncMock(return_value=NS(data=NS(number_id="id")))
    monkeypatch.setattr(number.Numbers, "create", create)
    data = NS(phone_number=None, state="active")
    monkeypatch.setattr(
        number.Numbers, "retrieve", AsyncMock(return_value=NS(data=data))
    )
    result = CliRunner().invoke(cli, ["number", "create", "--yes", "--plan", "rent"])
    assert result.exit_code == 0, result.output
    assert create.call_args.kwargs["billing_preference"] == "rent"


def test_mailbox_create_forwards_plan(monkeypatch, fake_number_client):
    buy = AsyncMock(return_value="id")
    monkeypatch.setattr(mailbox, "_buy_mailbox", buy)
    data = NS(address=None, status="active")
    monkeypatch.setattr(
        mailbox.Mailboxes, "retrieve", AsyncMock(return_value=NS(data=data))
    )
    result = CliRunner().invoke(cli, ["mailbox", "create", "--yes", "--plan", "rent"])
    assert result.exit_code == 0, result.output
    buy.assert_awaited_once_with("rent", 600)


def patch_purchase(monkeypatch, module, resource_id):
    """Make the create command's purchase return an already created resource."""
    buy = "_buy_number" if module is number else "_buy_mailbox"
    monkeypatch.setattr(module, buy, AsyncMock(return_value=resource_id))


def patch_included(monkeypatch, module, mock):
    if module is number:
        monkeypatch.setattr(number, "_included_remaining", mock)
    else:
        monkeypatch.setattr(mailbox, "_included_remaining", mock)


@pytest.mark.parametrize(
    "group,module,name,args",
    [
        ("number", number, "Numbers", ["--country", "US"]),
        ("mailbox", mailbox, "Mailbox", []),
    ],
)
@pytest.mark.parametrize("as_json", [False, True])
def test_included_command(
    monkeypatch, group, module, name, args, as_json, fake_number_client
):
    available = AsyncMock(return_value=2)
    patch_included(monkeypatch, module, available)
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
    available.assert_awaited_once_with(*(["US"] if group == "number" else []))


@pytest.mark.parametrize(
    "group,module,name,args",
    [
        ("number", number, "Numbers", ["--country", "US"]),
        ("mailbox", mailbox, "Mailbox", []),
    ],
)
def test_included_zero_is_not_misrepresented(
    monkeypatch, group, module, name, args, fake_number_client
):
    patch_included(monkeypatch, module, AsyncMock(return_value=0))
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
        number.Numbers,
        "countries",
        AsyncMock(return_value=NS(data=NS(items=countries))),
    )
    available = AsyncMock(
        side_effect=lambda country, **kwargs: {"us": 3, "gb": 0}[country]
    )
    monkeypatch.setattr(number, "_included_remaining", available)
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
        number.Numbers,
        "countries",
        AsyncMock(return_value=NS(data=NS(items=countries))),
    )
    monkeypatch.setattr(
        number,
        "_included_remaining",
        AsyncMock(side_effect=lambda country, **kwargs: {"us": 3, "gb": 0}[country]),
    )
    picker = AsyncMock(return_value=None)
    monkeypatch.setattr(number, "select_prompt", picker)
    result = CliRunner().invoke(cli, ["number", "create", "--yes"])
    assert result.exit_code != 0  # picker cancellation
    choices = picker.call_args.args[1]
    assert [choice.value for choice in choices] == ["us", "gb"]
    assert "United States" in choices[0].label and "3 included left" in choices[0].label
    assert "United Kingdom" in choices[1].label and "0 included" in choices[1].label


def test_number_picker_uses_api_country_name(monkeypatch, fake_number_client):
    monkeypatch.setattr(number, "is_interactive", lambda: True)
    monkeypatch.setattr(
        number.Numbers,
        "countries",
        AsyncMock(
            return_value=NS(
                data=NS(items=[NS(country="nl", name="Netherlands", in_stock=True)])
            )
        ),
    )
    monkeypatch.setattr(number, "_included_remaining", AsyncMock(return_value=0))
    picker = AsyncMock(return_value=None)
    monkeypatch.setattr(number, "select_prompt", picker)
    CliRunner().invoke(cli, ["number", "create", "--yes"])
    assert picker.await_args.args[1][0].label == "Netherlands (nl) · 0 included"


def test_country_label_falls_back_to_code():
    from mobilerun.cli.base.choices import country_label

    assert country_label("ZZ", "New Country") == "New Country (ZZ)"
    assert country_label("ZZ", "") == "ZZ"


def test_proxy_countries_displays_api_names(monkeypatch):
    monkeypatch.setattr(
        proxy.Proxies,
        "countries",
        AsyncMock(
            return_value=[NS(code="zz", name="New Country", proxy_types=["mobile"])]
        ),
    )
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
        number.Numbers,
        "countries",
        AsyncMock(return_value=NS(data=NS(items=countries))),
    )

    async def capacity(country, **kwargs):
        if country == "gb":
            raise RuntimeError("internal detail")
        return 3

    monkeypatch.setattr(number, "_included_remaining", capacity)
    picker = AsyncMock(return_value="gb")
    monkeypatch.setattr(number, "is_interactive", lambda: True)
    monkeypatch.setattr(number, "select_prompt", picker)
    created = []
    if command == "create":

        async def buy(country, plan, payment_timeout):
            created.append({"country": country, "billing_preference": plan})
            return "n1"

        monkeypatch.setattr(number, "_buy_number", buy)
        monkeypatch.setattr(
            number.Numbers,
            "retrieve",
            AsyncMock(return_value=NS(data=NS(state="active", phone_number="+1555"))),
        )
    args = ["number", command] + (
        ["--json"] if command == "included" else ["--plan", "rent", "--yes"]
    )
    result = CliRunner().invoke(cli, args)
    assert fake_number_client == ["enter", "exit"]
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
            created[0]["country"] == "gb" and created[0]["billing_preference"] == "rent"
        )
        choices = picker.call_args.args[1]
        assert (
            choices[1].value == "gb"
            and "included count unavailable" in choices[1].label
        )


@pytest.mark.parametrize("error", [CloudAuthenticationError, CloudPermissionDenied])
@pytest.mark.parametrize("command", ["included", "create"])
def test_country_capacity_auth_error_is_not_swallowed(
    monkeypatch, command, error, fake_number_client
):
    countries = [NS(country="us", name="United States", in_stock=True)]
    monkeypatch.setattr(
        number.Numbers,
        "countries",
        AsyncMock(return_value=NS(data=NS(items=countries))),
    )
    monkeypatch.setattr(
        number,
        "_included_remaining",
        AsyncMock(side_effect=error(status=401)),
    )
    monkeypatch.setattr(number, "is_interactive", lambda: True)
    picker = AsyncMock()
    monkeypatch.setattr(number, "select_prompt", picker)
    args = [command, "--yes"] if command == "create" else [command]
    result = CliRunner().invoke(number.number, args)
    assert fake_number_client == ["enter", "exit"]
    assert result.exit_code != 0
    assert "HTTP 401" in result.stderr
    assert (
        "login" if error is CloudAuthenticationError else "permission"
    ) in result.stderr
    picker.assert_not_called()
    assert "unavailable for" not in result.stderr


@pytest.mark.parametrize("command", ["included", "create"])
def test_empty_country_inventory(monkeypatch, command, fake_number_client):
    monkeypatch.setattr(
        number.Numbers,
        "countries",
        AsyncMock(return_value=NS(data=NS(items=[]))),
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
        number.Numbers,
        "countries",
        AsyncMock(return_value=NS(data=NS(items=countries))),
    )
    monkeypatch.setattr(
        number,
        "get_settings",
        lambda: NS(MOBILERUN_CLOUD_NUMBER_CAPACITY_CONCURRENCY=2),
    )
    active = 0
    peak = 0
    clients = []

    async def capacity(country, *, client):
        nonlocal active, peak
        clients.append(client)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return 1

    monkeypatch.setattr(number, "_included_remaining", capacity)
    result = CliRunner().invoke(number.number, ["included", "--json"])
    assert result.exit_code == 0, result.output
    assert peak == 2 and len({id(client) for client in clients}) == 1


def test_country_capacity_failure_human_table(monkeypatch, fake_number_client):
    countries = [NS(country="gb", name="United Kingdom", in_stock=True)]
    monkeypatch.setattr(
        number.Numbers,
        "countries",
        AsyncMock(return_value=NS(data=NS(items=countries))),
    )
    monkeypatch.setattr(
        number,
        "_included_remaining",
        AsyncMock(side_effect=RuntimeError("private")),
    )
    result = CliRunner().invoke(number.number, ["included"])
    assert result.exit_code == 0
    assert (
        "United Kingdom" in result.stdout
        and "gb" in result.stdout
        and "unavailable" in result.stdout
    )
    assert result.stderr.count("Warning:") == 1 and "private" not in result.stderr


def test_resource_picker_status_and_order(monkeypatch):
    monkeypatch.setattr(
        choices.Mailboxes,
        "list",
        AsyncMock(
            return_value=[
                NS(id="m1", address="a", status="failed"),
                NS(id="m2", address="b", status="active"),
            ]
        ),
    )
    monkeypatch.setattr(
        choices.Numbers,
        "list",
        AsyncMock(
            return_value=[
                NS(id="n1", phone_number="1", state="failed"),
                NS(id="n2", phone_number="2", state="active"),
            ]
        ),
    )
    listing = AsyncMock(
        side_effect=[
            NS(
                items=[NS(id="p1", country="us", status="inactive", type="mobile")],
                pagination=NS(has_next=True),
            ),
            NS(
                items=[NS(id="p2", country="gb", status="active", type="residential")],
                pagination=NS(has_next=False),
            ),
        ]
    )
    monkeypatch.setattr(choices.Proxies, "list", listing)
    ctx = click.Context(click.Command("test"))
    proxy_choices = choices.proxies(ctx)
    for result, ids, status in [
        (choices.mailboxes(ctx), ["m2", "m1"], "failed"),
        (choices.numbers(ctx), ["n2", "n1"], "failed"),
        (proxy_choices, ["p2", "p1"], "inactive"),
    ]:
        assert [item.value for item in result] == ids
        assert status in (result[1].hint or result[1].label)
    assert "residential" in proxy_choices[0].hint
    assert listing.await_count == 2


@pytest.fixture
def proxy_phone(monkeypatch):
    phone = fake_device()
    closed = AsyncMock()
    write = AsyncMock()
    prompt = AsyncMock()

    async def get(collection, identifier):
        assert identifier == PHONE_ID
        hitl_gate = collection._hitl_gate

        async def set_proxy(value, *, replace):
            if not replace and state.occupied:
                raise ProxyAlreadyConfigured("occupied")
            assert await hitl_gate("device.set_proxy", {"replace": replace})
            await write(value, replace=replace)

        monkeypatch.setattr(phone, "set_proxy", set_proxy)

        async def close():
            await closed(PHONE_ID)

        monkeypatch.setattr(phone, "aclose", close)
        return phone

    state = NS(
        occupied=False,
        closed=closed,
        write=write,
        prompt=prompt,
        list_cloud_devices=AsyncMock(),
        core_prompt=AsyncMock(return_value=True),
    )
    from tests.support.devices import inventory_rows

    monkeypatch.setattr("mobilerun_core.domains.CloudDevices.get", get)
    monkeypatch.setattr(
        "mobilerun_core.domains.CloudDevices.list",
        inventory_rows(state.list_cloud_devices),
    )
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "fake-key"
    )
    monkeypatch.setattr(phone, "device_id", PHONE_ID)
    monkeypatch.setattr(proxy, "confirm_prompt_async", prompt)
    monkeypatch.setattr(approval, "confirm_prompt_async", state.core_prompt)
    monkeypatch.setattr(
        phone,
        "proxy_status",
        AsyncMock(return_value=ProxyStatus(True, "socks5", "proxy")),
    )
    return state


def test_proxy_bind_picks_device_and_reports_progress(monkeypatch, proxy_phone):
    monkeypatch.setattr(device, "is_interactive", lambda: True)
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    proxy_phone.list_cloud_devices.return_value = [
        DeviceInfo(PHONE_ID, "cloud", name="Phone")
    ]
    seen = []

    async def catalogue():
        proxy_phone.list_cloud_devices.assert_awaited_once_with()
        yield NS(ref=ConnectProxyRef("proxy"), status="active", country="US")

    async def select(label, choices):
        seen.append((label, [item.value for item in choices]))
        return choices[0].value

    monkeypatch.setattr(proxy, "list_connect_proxies", catalogue)
    monkeypatch.setattr(pickers, "select_prompt_async", select)
    result = CliRunner().invoke(proxy.proxy, ["bind", "--yes"])
    assert result.exit_code == 0, result.output
    assert seen == [("proxy ID", ["proxy", "__manual__"])]
    assert "Binding proxy" in result.stderr
    assert f"✓ Bound proxy proxy to {PHONE_ID}" in result.stdout
    proxy_phone.write.assert_awaited_once_with(ConnectProxyRef("proxy"), replace=False)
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
    if approved:
        proxy_phone.core_prompt.assert_awaited_once()
        proxy_phone.write.assert_awaited_once_with(
            ConnectProxyRef("proxy"), replace=True
        )
    else:
        proxy_phone.core_prompt.assert_not_awaited()
        assert "Cancelled.\n" in result.stderr
        assert not result.stdout
        proxy_phone.write.assert_not_awaited()
    proxy_phone.closed.assert_awaited_once_with(PHONE_ID)


def test_proxy_bind_noninteractive_conflict_recommends_force(monkeypatch, proxy_phone):
    monkeypatch.setattr(menu, "is_interactive", lambda: False)
    proxy_phone.occupied = True
    result = CliRunner().invoke(proxy.proxy, ["bind", "proxy", PHONE_ID])
    assert result.exit_code != 0
    assert "--force" in result.output
    assert "force=True" not in result.output
    proxy_phone.prompt.assert_not_awaited()
    proxy_phone.write.assert_not_awaited()


def test_proxy_bind_force_replaces_unattended_without_confirmation(
    monkeypatch, proxy_phone
):
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    proxy_phone.occupied = True
    runner = CliRunner()
    args = ["bind", "proxy", PHONE_ID, "--force", "--yes"]

    approved = runner.invoke(proxy.proxy, args)
    assert approved.exit_code == 0, approved.output
    proxy_phone.write.assert_awaited_once_with(ConnectProxyRef("proxy"), replace=True)
    proxy_phone.prompt.assert_not_awaited()


def test_proxy_confirmation_default_and_escape(monkeypatch):
    import asyncio

    from mobilerun.cli.base import prompts

    select = AsyncMock(side_effect=["yes", "no", None])
    monkeypatch.setattr(prompts, "select_prompt_async", select)

    async def scenario():
        assert await prompts.confirm_prompt_async("Replace?", default=True)
        assert not await prompts.confirm_prompt_async("Replace?")
        assert not await prompts.confirm_prompt_async("Replace?", default=True)

    asyncio.run(scenario())
    assert [call.kwargs["default"] for call in select.await_args_list] == [
        "yes",
        "no",
        "yes",
    ]


def test_code_timeout_validation():
    runner = CliRunner()
    for command, args in (
        (number.number, ["code", "n1"]),
        (mailbox.mailbox, ["code", "m1"]),
    ):
        result = runner.invoke(command, [*args, "--timeout", "0"])
        assert result.exit_code == 2, result.output
    text = runner.invoke(number.number, ["--help"]).output
    assert "code " in text and "sms " not in text


def test_status_commands_show_resource(monkeypatch):
    monkeypatch.setattr(
        number.Numbers,
        "retrieve",
        AsyncMock(
            return_value=NS(
                data=NS(
                    id="n1",
                    state="active",
                    phone_number="+123",
                    device_binding=NS(device_id="d1"),
                )
            )
        ),
    )
    from mobilerun.clients.cloud.resources.mailboxes import Mailboxes

    monkeypatch.setattr(
        Mailboxes,
        "retrieve",
        AsyncMock(
            return_value=NS(data=NS(id="m1", status="active", address="a@example.com"))
        ),
        raising=False,
    )
    runner = CliRunner()
    n = runner.invoke(number.number, ["status", "n1", "--json"])
    m = runner.invoke(mailbox.mailbox, ["status", "m1", "--json"])
    assert n.exit_code == 0, n.output
    assert json.loads(n.stdout) == {
        "id": "n1",
        "status": "active",
        "phone_number": "+123",
        "device_id": "d1",
    }
    assert m.exit_code == 0, m.output
    assert json.loads(m.stdout) == {
        "id": "m1",
        "status": "active",
        "address": "a@example.com",
    }


def patch_code_timeout(monkeypatch, module):
    """Make the code command time out; return the mock to inspect its call."""
    wait = AsyncMock(side_effect=TimeoutError())
    if module is number:
        from contextlib import nullcontext

        monkeypatch.setattr(number, "cloud_client", lambda: nullcontext(object()))
        monkeypatch.setattr(number, "wait_for_code", wait)
    else:
        monkeypatch.setattr(mailbox.Mailboxes, "wait_for_otp", wait)
    return wait


def test_code_timeout_is_actionable(monkeypatch):
    for module, group, resource in (
        (number, number.number, "n1"),
        (mailbox, mailbox.mailbox, "m1"),
    ):
        client = number.Numbers if module is number else mailbox.Mailboxes
        monkeypatch.setattr(
            client, "retrieve", AsyncMock(side_effect=RuntimeError("offline"))
        )
        wait = patch_code_timeout(monkeypatch, module)
        result = CliRunner().invoke(
            group, ["code", resource, "--timeout", "2", "--sender", "example"]
        )
        assert result.exit_code != 0
        if module is number:
            assert wait.await_args.args[0].id == resource
            assert wait.await_args.kwargs == {"sender": "example", "timeout": 2}
        else:
            wait.assert_awaited_once_with(resource, "example", 2)
        assert resource in result.stderr and "2s" in result.stderr
        assert "--timeout" in result.stderr and not result.stdout


def test_number_messages_countries_and_send(monkeypatch):
    from pydantic import BaseModel

    class Message(BaseModel):
        body: str

    messages = AsyncMock(return_value=[Message(body="hello")])

    class Country(BaseModel):
        country: str
        name: str
        in_stock: bool

    countries = AsyncMock(
        return_value=NS(
            data=NS(items=[Country(country="nl", name="Netherlands", in_stock=True)])
        )
    )
    send = AsyncMock()
    monkeypatch.setattr(number.Numbers, "messages", messages)
    monkeypatch.setattr(number.Numbers, "countries", countries)
    monkeypatch.setattr(number.Numbers, "send", send)
    runner = CliRunner()
    result = runner.invoke(number.number, ["messages", "n1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [{"body": "hello"}]
    result = runner.invoke(number.number, ["countries", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [
        {"country": "nl", "name": "Netherlands", "in_stock": True}
    ]
    result = runner.invoke(number.number, ["send", "n1", "+123", "Hi", "--yes"])
    assert result.exit_code == 0, result.output
    send.assert_awaited_once_with("n1", "+123", "Hi")


def test_create_reports_address_and_state(monkeypatch):
    for module, group, resource, data in (
        (
            number,
            number.number,
            "n1",
            NS(id="n1", state="active", phone_number="+123"),
        ),
        (
            mailbox,
            mailbox.mailbox,
            "m1",
            NS(id="m1", status="active", address="a@example.com"),
        ),
    ):
        patch_purchase(monkeypatch, module, resource)
        client = number.Numbers if module is number else mailbox.Mailboxes
        monkeypatch.setattr(client, "retrieve", AsyncMock(return_value=NS(data=data)))
        result = CliRunner().invoke(group, ["create", "--yes", "--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["id"] == resource and payload["status"] == "active"
        assert (
            payload.get("phone_number") == "+123"
            or payload.get("address") == "a@example.com"
        )


def test_proxy_json_buy_bind(monkeypatch, proxy_phone):
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: True)

    async def confirm(message, **kwargs):
        print(message)
        return True

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)

    async def buy(*a, **k):
        print("Complete payment: example")
        return NS(id="p1", status="active")

    monkeypatch.setattr(proxy.Proxies, "buy", buy)
    runner = CliRunner()
    result = runner.invoke(
        proxy.proxy,
        ["create", "--country", "US", "--json"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == "p1"
    assert (
        "Create a Connect proxy?\nIf payment is needed, a payment link opens before the proxy is active."
        in result.stderr
    )
    assert "Complete payment" in result.stderr
    result = runner.invoke(proxy.proxy, ["bind", "p1", PHONE_ID, "--json", "--yes"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "id": "p1",
        "status": "connected",
        "device_id": PHONE_ID,
    }
    assert "Binding proxy" in result.stderr
    proxy_phone.write.assert_awaited_once_with(ConnectProxyRef("p1"), replace=False)


def test_create_retrieval_failure_preserves_success(monkeypatch):
    for module, group, client in (
        (number, number.number, number.Numbers),
        (mailbox, mailbox.mailbox, mailbox.Mailboxes),
    ):
        patch_purchase(monkeypatch, module, "r1")
        monkeypatch.setattr(
            client,
            "retrieve",
            AsyncMock(side_effect=RuntimeError("network unavailable")),
        )
        result = CliRunner().invoke(group, ["create", "--yes", "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == {"id": "r1", "status": "unknown"}
        assert (
            "r1" in result.stderr
            and "created; details unavailable" in result.stderr
            and "RuntimeError" in result.stderr
        )


def test_timeout_does_not_echo_contact_details(monkeypatch):
    for module, group, client, attr, address in (
        (number, number.number, number.Numbers, "phone_number", "+123"),
        (mailbox, mailbox.mailbox, mailbox.Mailboxes, "address", "a@example.com"),
    ):
        patch_code_timeout(monkeypatch, module)
        retrieve = AsyncMock(return_value=NS(data=NS(**{attr: address})))
        monkeypatch.setattr(client, "retrieve", retrieve)
        result = CliRunner().invoke(group, ["code", "r1", "--timeout", "2"])
        assert result.exit_code == 1
        assert "r1" in result.stderr and "--timeout" in result.stderr
        assert address not in result.output and not result.stdout
        retrieve.assert_not_awaited()


def test_create_warning_does_not_expose_unexpected_exception_text(monkeypatch):
    patch_purchase(monkeypatch, number, "n1")
    monkeypatch.setattr(
        number.Numbers,
        "retrieve",
        AsyncMock(side_effect=RuntimeError("secret-token")),
    )
    result = CliRunner().invoke(number.number, ["create", "--yes", "--json"])
    assert result.exit_code == 0
    assert "secret-token" not in result.output
    assert "RuntimeError" in result.stderr


def test_confirmed_number_mailbox_create_json_and_checkout_stderr(monkeypatch):
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: True)

    async def confirm(message, **kwargs):
        print(message)
        return True

    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)
    for module, group, client in (
        (number, number.number, number.Numbers),
        (mailbox, mailbox.mailbox, mailbox.Mailboxes),
    ):

        async def purchase(*args, **kwargs):
            print("Complete payment: example")
            return "r1"

        monkeypatch.setattr(
            module, "_buy_number" if module is number else "_buy_mailbox", purchase
        )
        monkeypatch.setattr(
            client,
            "retrieve",
            AsyncMock(
                return_value=NS(
                    data=NS(
                        id="r1",
                        state="active",
                        status="active",
                        phone_number="+123",
                        address="a@example.com",
                    )
                )
            ),
        )
        result = CliRunner().invoke(group, ["create", "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["id"] == "r1"
        assert (
            f"Create a {'phone number' if group.name == 'number' else 'mailbox'}?\nIt uses your plan's included allowance. If it exceeds the allowance, a payment link opens to complete the purchase."
            in (result.stderr)
        )
        assert "Complete payment" in result.stderr
