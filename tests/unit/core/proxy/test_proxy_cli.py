"""CLI coverage of product projection, billing and the core device seam."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AsyncDevice,
    ConnectProxyRef,
    ProxyStatus,
)

import mobilerun.cli.proxy as group
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.clients.cloud.transport import client as cloud_transport
from tests.support.devices import FakeDriver


def test_proxy_help_exposes_create_not_buy():
    result = CliRunner().invoke(group.proxy, ["--help"])
    assert result.exit_code == 0
    assert "create" in result.output
    assert "buy" not in result.output


def test_proxy_countries_json_and_filter(monkeypatch):
    catalogue = AsyncMock(
        return_value=[
            SimpleNamespace(code="de", name="Germany", proxy_types=["residential"])
        ]
    )
    monkeypatch.setattr(group.Proxies, "countries", catalogue)
    result = CliRunner().invoke(
        group.proxy, ["countries", "--type", "residential", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [
        {"country": "de", "name": "Germany", "types": ["residential"]}
    ]
    catalogue.assert_awaited_once_with("residential")


def test_proxy_countries_table(monkeypatch):
    monkeypatch.setattr(
        group.Proxies,
        "countries",
        AsyncMock(
            return_value=[
                SimpleNamespace(
                    code="de",
                    name="Germany",
                    proxy_types=["residential", "dedicated_residential"],
                )
            ]
        ),
    )
    result = CliRunner().invoke(group.proxy, ["countries"])
    assert result.exit_code == 0, result.output
    assert "Germany (de)" in result.output
    assert "residential, dedicated_residential" in result.output


def test_proxy_countries_catalogue_reads_all_pages():
    listing = AsyncMock(
        side_effect=[
            SimpleNamespace(
                items=[SimpleNamespace(code="de")],
                pagination=SimpleNamespace(has_next=True),
            ),
            SimpleNamespace(
                items=[SimpleNamespace(code="nl")],
                pagination=SimpleNamespace(has_next=False),
            ),
        ]
    )

    client = SimpleNamespace(
        connect=SimpleNamespace(countries=SimpleNamespace(list=listing))
    )
    import asyncio

    items = asyncio.run(group.Proxies(client=client).countries("residential"))
    assert [item.code for item in items] == ["de", "nl"]
    assert listing.await_args_list[1].kwargs == {
        "page": 2,
        "page_size": 100,
        "type": "residential",
    }


@pytest.mark.parametrize("name", ["proxies", "numbers", "mailboxes"])
def test_resource_picker_uses_command_base_url(monkeypatch, name):
    import click

    from mobilerun.cli.base import choices

    seen = []

    class Resource:
        def __init__(self, *, base_url):
            seen.append(base_url)

        async def list(self, **kwargs):
            if name == "proxies":
                return SimpleNamespace(
                    items=[], pagination=SimpleNamespace(has_next=False)
                )
            return []

    monkeypatch.setattr(
        choices,
        {"proxies": "Proxies", "numbers": "Numbers", "mailboxes": "Mailboxes"}[name],
        Resource,
    )
    ctx = click.Context(click.Command("test"))
    ctx.params["base_url"] = "https://example.test"
    assert getattr(choices, name)(ctx) == []
    assert seen == ["https://example.test"]


def test_proxy_create_interactive_selects_type_then_country_before_confirmation(
    monkeypatch,
):
    monkeypatch.setattr(group.menu, "is_interactive", lambda: True)
    catalogue = AsyncMock(
        return_value=[
            SimpleNamespace(code="de", name="Germany", proxy_types=["residential"])
        ]
    )
    monkeypatch.setattr(group.Proxies, "countries", catalogue)
    picker = AsyncMock(side_effect=["residential", "de"])
    monkeypatch.setattr(group, "select_prompt_async", picker, raising=False)
    confirm = AsyncMock(side_effect=__import__("click").Abort())
    monkeypatch.setattr(group, "confirm_paid_action", confirm)
    result = CliRunner().invoke(group.proxy, ["create"])
    assert result.exit_code != 0
    assert picker.await_count == 2
    assert picker.await_args_list[1].args[1][0].label == "Germany (de)"
    catalogue.assert_awaited_once_with("residential")
    confirm.assert_awaited_once()


def test_cli_lists_and_reads_only_safe_account_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = SimpleNamespace(
        id="id-1",
        country="de",
        type="residential",
        status="active",
        name="socks5://user-canary:password-canary@example.test:1080",
        billing_mode="included",
        password="password-canary",
    )
    monkeypatch.setattr(Proxies, "retrieve", AsyncMock(return_value=row))
    catalogue = AsyncMock(
        return_value=SimpleNamespace(
            items=[row], pagination=SimpleNamespace(has_next=False)
        )
    )
    monkeypatch.setattr(Proxies, "list", catalogue)
    cli = CliRunner()
    status = cli.invoke(group.proxy, ["status", row.id, "--json"])
    included = cli.invoke(group.proxy, ["included", "--json"])
    assert status.exit_code == included.exit_code == 0
    assert json.loads(status.stdout) == {
        "id": "id-1",
        "country": "de",
        "status": "active",
        "type": "residential",
    }
    assert json.loads(included.stdout) == [json.loads(status.stdout)]
    assert catalogue.await_args is not None
    assert catalogue.await_args.kwargs["included_only"] is True
    assert "canary" not in status.output + included.output


@pytest.mark.parametrize(
    "case", ["first", "first_without_yes", "force", "approve", "unapproved"]
)
def test_cli_bind_uses_core_approval_and_separate_replacement_consent(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    calls: list[object] = []
    closed: list[str] = []
    phone_id = "818c5ba1-e22a-4cc8-8408-aeef33d443cf"
    occupied = case in {"force", "approve", "unapproved"}

    class ProxyDevice(AsyncDevice):
        proxy_types = (ConnectProxyRef,)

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
    async def owner(*, hitl_gate: approval.AsyncHitlGate, **kwargs):
        phone = ProxyDevice.from_driver(
            FakeDriver(device_id=phone_id), hitl_gate=hitl_gate
        )

        async def connect(identifier, *, backend):
            assert identifier == phone_id and backend == "cloud"
            return phone

        try:
            yield SimpleNamespace(connect=connect)
        finally:
            await phone.aclose()
            closed.append(phone_id)

    monkeypatch.setattr(selection, "AsyncMobilerun", owner)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", owner)
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test-bearer"
    )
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
    assert calls == [ConnectProxyRef("id-1")]
    assert prompt.await_count == int(case == "approve")
