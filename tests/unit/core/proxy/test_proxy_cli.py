"""CLI coverage of product projection, billing and the core device seam."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AsyncDevice,
    Proxy,
    ProxyStatus,
    Socks5Proxy,
)

import mobilerun.cli.proxy as group
from mobilerun.cli.devices.base import selection
from mobilerun.cli.utils import approval
from mobilerun.clients.cloud.transport import client as cloud_transport
from tests.support.async_listing import listing_mock
from tests.support.devices import FakeDriver


def use_proxies(monkeypatch, **methods):
    @asynccontextmanager
    async def owner():
        yield SimpleNamespace(proxies=SimpleNamespace(**methods))

    monkeypatch.setattr(group, "AsyncMobilerun", owner)


def test_list_proxies_filters_included_across_pages():
    import asyncio

    from mobilerun.clients.cloud.billing.proxies import list_proxies

    included = SimpleNamespace(
        billing_mode="included", type="residential", country="de"
    )
    paid = SimpleNamespace(billing_mode="rental", type="residential", country="de")
    listing = AsyncMock(
        side_effect=[
            SimpleNamespace(items=[paid], pagination=SimpleNamespace(has_next=True)),
            SimpleNamespace(
                items=[included], pagination=SimpleNamespace(has_next=False)
            ),
        ]
    )
    run = SimpleNamespace(
        client=SimpleNamespace(
            connect=SimpleNamespace(proxies=SimpleNamespace(list=listing))
        )
    )
    assert asyncio.run(
        list_proxies(run, included=True, country="de", proxy_type="residential")
    ) == [included]
    assert listing.await_count == 2


def test_create_rents_dedicated_proxy_on_the_open_run(monkeypatch):
    create = AsyncMock(return_value=SimpleNamespace(id="proxy-1", status="active"))
    run = SimpleNamespace(proxies=SimpleNamespace(create=create))

    @asynccontextmanager
    async def owner():
        yield run

    async def finish(run_arg, pending, **kwargs):
        assert run_arg is run
        assert kwargs == {"on_checkout": group.browser_checkout, "timeout": 600}
        return await pending

    monkeypatch.setattr(group, "AsyncMobilerun", owner)
    monkeypatch.setattr(group, "checkout", finish, raising=False)
    result = CliRunner().invoke(
        group.proxy,
        [
            "create",
            "--country",
            "DE",
            "--type",
            "dedicated_residential",
            "--yes",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    create.assert_awaited_once_with(country="de", type="dedicated_residential")
    assert json.loads(result.stdout)["id"] == "proxy-1"


@pytest.mark.parametrize(
    "args,message",
    [
        (["--plan", "included", "--type", "mobile"], "--plan included requires"),
        (["--plan", "rent", "--type", "residential"], "--plan rent requires"),
    ],
)
def test_create_rejects_impossible_plan_and_type(monkeypatch, args, message):
    opened = AsyncMock()
    monkeypatch.setattr(group, "AsyncMobilerun", opened)
    result = CliRunner().invoke(
        group.proxy, ["create", "--country", "DE", *args, "--yes"]
    )
    assert result.exit_code == 2, result.output
    assert message in result.output
    opened.assert_not_called()


@pytest.mark.parametrize("plan", [[], ["--plan", "included"]])
@pytest.mark.parametrize("available", [True, False])
def test_residential_reuses_active_included_capacity_without_purchase(
    monkeypatch, available, plan
):
    rows = [
        SimpleNamespace(
            id="pending", status="pending_payment", type="residential", country="de"
        )
    ]
    if available:
        rows.append(
            SimpleNamespace(
                id="ready", status="active", type="residential", country="de"
            )
        )
    listing = AsyncMock(return_value=rows)
    connect = AsyncMock(return_value=SimpleNamespace(id="ready", status="active"))
    create = AsyncMock()
    use_proxies(monkeypatch, connect=connect, create=create)
    monkeypatch.setattr(group, "list_proxies", listing)
    result = CliRunner().invoke(
        group.proxy,
        ["create", "--country", "DE", "--type", "residential", *plan, "-y", "--json"],
    )
    assert listing.await_args.kwargs == {
        "country": "de",
        "proxy_type": "residential",
        "included": True,
    }
    create.assert_not_awaited()
    if available:
        assert result.exit_code == 0, result.output
        connect.assert_awaited_once_with("ready")
        assert json.loads(result.stdout)["id"] == "ready"
    else:
        assert result.exit_code != 0
        assert (
            "No active included residential Connect proxy found in the requested country"
            in result.output
        )
        connect.assert_not_awaited()


@pytest.mark.parametrize("as_json", [True, False], ids=["filtered-json", "table"])
def test_proxy_countries_render_and_forward_filter(monkeypatch, as_json):
    types = ["residential"] if as_json else ["residential", "dedicated_residential"]
    catalogue = AsyncMock(
        return_value=[SimpleNamespace(code="de", name="Germany", proxy_types=types)]
    )
    use_proxies(monkeypatch, countries=catalogue)
    arguments = ["--type", "residential", "--json"] if as_json else []
    result = CliRunner().invoke(group.proxy, ["countries", *arguments])
    assert result.exit_code == 0, result.output
    if as_json:
        assert json.loads(result.stdout) == [
            {"country": "de", "name": "Germany", "types": types}
        ]
    else:
        assert "Germany (de)" in result.output
        assert "residential, dedicated_residential" in result.output
    catalogue.assert_awaited_once_with("residential" if as_json else None)


def test_proxy_picker_uses_core_run_and_filters_usable(monkeypatch):
    import click

    from mobilerun.cli.base import choices

    listing = listing_mock(
        [
            SimpleNamespace(id="ended", status="ended", country="de", type="mobile"),
            SimpleNamespace(id="active", status="active", country="de", type="mobile"),
            SimpleNamespace(
                id="cancel", status="cancelling", country="us", type="residential"
            ),
        ]
    )
    seen = []

    @asynccontextmanager
    async def owner(**kwargs):
        seen.append(kwargs)
        yield SimpleNamespace(proxies=SimpleNamespace(list=listing))

    monkeypatch.setattr(choices, "open_client", owner)
    ctx = click.Context(click.Command("test"))
    ctx.params["base_url"] = "https://example.test"
    result = choices.proxies(ctx, usable_only=True)
    assert [item.value for item in result] == ["active", "cancel"]
    assert seen == [{"base_url": "https://example.test", "cloud": True}]
    listing.assert_called_once_with()


@pytest.mark.parametrize("name", ["numbers", "mailboxes"])
def test_resource_picker_uses_command_base_url(monkeypatch, name):
    import click

    from mobilerun.cli.base import choices

    seen = []

    listing = listing_mock()

    @asynccontextmanager
    async def owner(**kwargs):
        seen.append(kwargs)
        yield SimpleNamespace(
            **{
                ("phone_numbers" if name == "numbers" else name): SimpleNamespace(
                    list=listing
                )
            }
        )

    monkeypatch.setattr(choices, "open_client", owner)
    ctx = click.Context(click.Command("test"))
    ctx.params["base_url"] = "https://example.test"
    assert getattr(choices, name)(ctx) == []
    assert seen == [{"base_url": "https://example.test", "cloud": True}]
    listing.assert_called_once_with()


def test_proxy_create_interactive_confirms_then_selects_type_and_country(
    monkeypatch,
):
    monkeypatch.setattr(group.menu, "is_interactive", lambda: True)
    catalogue = AsyncMock(
        return_value=[
            SimpleNamespace(code="de", name="Germany", proxy_types=["residential"])
        ]
    )
    create = AsyncMock(side_effect=click.Abort())
    use_proxies(monkeypatch, countries=catalogue, create=create)
    picker = AsyncMock(side_effect=["dedicated_residential", "de"])
    monkeypatch.setattr(group, "select_prompt_async", picker, raising=False)

    async def confirm(charges):
        picker.assert_not_awaited()

    monkeypatch.setattr("mobilerun.cli.base.billing.confirm_paid_action", confirm)
    result = CliRunner().invoke(group.proxy, ["create"])
    assert result.exit_code != 0
    assert picker.await_count == 2
    assert picker.await_args_list[1].args[1][0].label == "Germany (de)"
    catalogue.assert_awaited_once_with("dedicated_residential")
    create.assert_awaited_once_with(country="de", type="dedicated_residential")


@pytest.mark.parametrize(
    "case", ["first", "first_without_yes", "force", "approve", "unapproved"]
)
def test_cli_bind_uses_core_approval_and_separate_replacement_consent(
    fake_cloud_login, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    calls: list[object] = []
    closed: list[str] = []
    phone_id = "818c5ba1-e22a-4cc8-8408-aeef33d443cf"
    occupied = case in {"force", "approve", "unapproved"}
    settings = Socks5Proxy("proxy.example", 1080)

    class TestProxy(Proxy):
        @property
        def id(self):
            return "id-1"

        def as_device_proxy(self):
            return settings

    connect_proxy = AsyncMock(return_value=TestProxy())

    class ProxyDevice(AsyncDevice):
        proxy_types = (Socks5Proxy,)

        async def _prepare_proxy_set(self, proxy):
            async def write():
                calls.append(proxy)

            current = (
                ProxyStatus(True, "socks5", "existing")
                if occupied
                else ProxyStatus(False, None, None)
            )
            return current, write

        async def _proxy_status(self):
            return ProxyStatus(True, "socks5", "id-1")

    @asynccontextmanager
    async def owner(**kwargs):
        phone = ProxyDevice.from_driver(FakeDriver(device_id=phone_id))

        async def connect(identifier, *, backend):
            assert identifier == phone_id and backend == "cloud"
            return phone

        try:
            yield SimpleNamespace(
                connect=connect,
                proxies=SimpleNamespace(connect=connect_proxy),
            )
        finally:
            await phone.aclose()
            closed.append(phone_id)

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    monkeypatch.setattr(group.menu, "is_interactive", lambda: case == "approve")
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(group, "confirm_prompt_async", prompt)
    args = ["bind", "id-1", phone_id, "--json"]
    if case != "first_without_yes":
        args.append("--yes")
    if case == "force":
        args.append("--force")
    success = CliRunner().invoke(group.proxy, args)
    assert closed == [phone_id]
    if case == "first_without_yes":
        assert success.exit_code == 1 and "--yes" in success.stderr
        assert calls == []
        assert success.stdout == ""
        return
    if case == "unapproved":
        assert success.exit_code == 1 and "--force" in success.output
        assert calls == []
        return
    assert success.exit_code == 0, success.output
    assert json.loads(success.stdout) == {
        "id": "id-1",
        "status": "connected",
        "device_id": phone_id,
    }
    assert calls == [settings]
    connect_proxy.assert_awaited_once_with("id-1")
    assert prompt.await_count == int(case == "approve")
