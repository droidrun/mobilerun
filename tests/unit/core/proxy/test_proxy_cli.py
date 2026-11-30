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

from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.proxy import group
from mobilerun.core.proxy import account
from tests.support.devices import FakeDriver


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
    monkeypatch.setattr(account.Proxies, "retrieve", AsyncMock(return_value=row))
    catalogue = AsyncMock(
        return_value=SimpleNamespace(
            items=[row], pagination=SimpleNamespace(has_next=False)
        )
    )
    monkeypatch.setattr(account.Proxies, "list", catalogue)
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
    monkeypatch.setattr(
        selection.LoginStore, "resolve_api_key", lambda self: "test-bearer"
    )
    monkeypatch.setattr(group.menu, "is_interactive", lambda: case == "approve")
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    prompt = AsyncMock(return_value=True)
    monkeypatch.setattr(group, "confirm_prompt_async", prompt)
    args = ["bind", "id-1", phone_id, "--billing", "no_commerce", "--json"]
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
