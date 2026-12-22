"""Core-backed resource selection and billing regressions."""

import asyncio
import json
from contextlib import asynccontextmanager
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import APIStatusError
from mobilerun_sdk import AsyncMobilerun as SDK

from mobilerun.cli.app import cli
from mobilerun.clients.cloud.billing.mailboxes import included_available


@pytest.mark.parametrize(
    ("group", "module", "endpoint", "command"),
    [
        (group, module, endpoint, command)
        for group, module, endpoint in (
            ("number", "phone_number", "/numbers/phones"),
            ("mailbox", "mailbox", "/mailboxes"),
            ("proxy", "proxy", "/connect/proxies"),
        )
        for command in (
            ("list", "status", "included") if group == "proxy" else ("list", "status")
        )
    ],
)
@pytest.mark.parametrize("as_json", [False, True], ids=["plain", "json"])
def test_resource_cli_renders_sdk_data(
    monkeypatch, group, module, endpoint, command, as_json
):
    resource_id = "resource-1"
    if group == "number":
        row = {
            "state": "active",
            "phoneNumber": "+15551234567",
            "countryCode": "US",
            "actions": {"bindDevice": True, "cancel": True, "send": True},
            "cancelAtPeriodEnd": False,
            "cancellable": True,
            "canSend": True,
            "lineCapabilities": {"sms": {"inbound": True, "outbound": True}},
        }
        expected = {"phone_number": "+15551234567"}
        if command == "status":
            expected.update(status="active", device_id=None)
        else:
            expected.update(state="active", country_code="US")
        plain = ("+15551234567", "device: none" if command == "status" else "US")
    elif group == "mailbox":
        row = {
            "status": "active",
            "address": "inbox@example.test",
            "billingMode": "rent",
            "cancelAtPeriodEnd": False,
            "createdAt": "2026-01-01T00:00:00Z",
            "inboundMessages": {"exhausted": False, "included": 10, "used": 0},
            "provider": "matix",
        }
        expected = {"status": "active", "address": "inbox@example.test"}
        plain = ("inbox@example.test",)
    else:
        row = {
            "status": "active",
            "country": "de",
            "type": "residential",
            "createdAt": "2026-01-01T00:00:00Z",
            "billingMode": "included",
            "name": "name-canary",
            "host": "host-canary.example.test",
            "port": 1234,
            "username": "user-canary",
        }
        if command == "status":
            row["password"] = "password-canary"
        expected = {"status": "active", "country": "de", "type": "residential"}
        plain = ("de", "residential")
    row["id"] = expected["id"] = resource_id

    def respond(request):
        assert request.method == "GET"
        assert request.url.path == (
            f"{endpoint}/{resource_id}" if command == "status" else endpoint
        )
        if command == "status":
            return httpx.Response(200, json=row if group == "proxy" else {"data": row})
        rows = [row]
        if command == "included":
            rows.append({**row, "id": "paid-proxy", "billingMode": "standalone_paid"})
        return httpx.Response(
            200,
            json={
                "items": rows,
                "pagination": {
                    "hasNext": False,
                    "hasPrev": False,
                    "page": 1,
                    "pages": 1,
                    "pageSize": 100,
                    "total": len(rows),
                },
            },
        )

    @asynccontextmanager
    async def run():
        async with (
            SDK(
                api_key="fixture-key",
                base_url="https://example.test/",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
                _strict_response_validation=True,
            ) as sdk,
            AsyncMobilerun(client=sdk) as core,
        ):
            yield core

    monkeypatch.setattr(import_module(f"mobilerun.cli.{module}"), "AsyncMobilerun", run)
    args = ["--debug", group, command]
    if command == "status":
        args.append(resource_id)
    if as_json:
        args.append("--json")
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    if as_json:
        assert json.loads(result.stdout) == (
            expected if command == "status" else [expected]
        )
    else:
        for value in (resource_id, "active", *plain):
            assert value in result.stdout
    assert "canary" not in result.output
    assert "paid-proxy" not in result.output


def test_mailbox_capacity_uses_borrowed_sdk(monkeypatch):
    import mobilerun.clients.cloud.billing.mailboxes as billing

    monkeypatch.setattr(
        billing,
        "Mailboxes",
        lambda **_: (_ for _ in ()).throw(AssertionError("old adapter used")),
        raising=False,
    )
    capacity = AsyncMock(
        return_value=SimpleNamespace(data=SimpleNamespace(status="active", remaining=3))
    )
    run = SimpleNamespace(
        client=SimpleNamespace(mailboxes=SimpleNamespace(capacity=capacity))
    )
    assert asyncio.run(included_available(run)) == 3
    capacity.assert_awaited_once_with()


def test_mailbox_capacity_propagates_sdk_error_unchanged():
    response = httpx.Response(503, request=httpx.Request("GET", "https://example.test"))
    error = APIStatusError("unavailable", response=response, body=None)
    capacity = AsyncMock(side_effect=error)
    run = SimpleNamespace(
        client=SimpleNamespace(mailboxes=SimpleNamespace(capacity=capacity))
    )
    with pytest.raises(APIStatusError) as caught:
        asyncio.run(included_available(run))
    assert caught.value is error
    capacity.assert_awaited_once_with()
