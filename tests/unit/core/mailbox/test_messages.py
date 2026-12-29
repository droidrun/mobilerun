"""Mailbox history, extension behavior, and readiness of purchased resources."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import APIStatusError
from mobilerun_sdk.types.mailboxes.message_list_response import (
    Item,
    MessageListResponse,
)

from mobilerun.cli import mailbox as mailbox_cli
from mobilerun.cli.app import cli
from mobilerun.clients.cloud.resources import numbers
from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.errors import PurchaseInProgress


def message(id="msg-1"):
    return Item(
        id=id,
        mailboxId="box-1",
        fromAddress="a@example.com",
        hasOtp=True,
        receivedAt="2025-01-01T00:00:00Z",
        subject="Your code",
        preview="Hello",
    )


def test_mailbox_messages_paginates_and_uses_existing_client():
    listing = AsyncMock(
        side_effect=[
            MessageListResponse(items=[message()], nextCursor="next"),
            MessageListResponse(items=[message("msg-2")]),
        ]
    )
    client = SimpleNamespace(
        mailboxes=SimpleNamespace(messages=SimpleNamespace(list=listing))
    )
    result = asyncio.run(Mailboxes(client=client).messages("box-1"))
    assert [item.id for item in result] == ["msg-1", "msg-2"]
    assert listing.await_args_list[1].kwargs["extra_query"]["cursor"] == "next"


@pytest.mark.parametrize("populated", [True, False], ids=["populated", "empty"])
def test_mailbox_messages_cli_json_and_text(monkeypatch, populated):
    monkeypatch.setattr(
        Mailboxes, "messages", AsyncMock(return_value=[message()] if populated else [])
    )
    runner = CliRunner()
    args = ["mailbox", "messages", "box-1"]
    result = runner.invoke(cli, [*args, "--json"])
    assert result.exit_code == 0, result.output
    entries = json.loads(result.stdout)
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    if populated:
        (entry,) = entries
        assert entry["from_address"] == "a@example.com"
        assert entry["has_otp"] is True
        assert entry["preview"] == "Hello"
        assert "a@example.com" in result.output
        assert "Your code" in result.output
        assert "Hello" in result.output
    else:
        assert entries == []
        assert "messages" in result.output.lower()


def _data(status, address=None):
    return SimpleNamespace(
        data=SimpleNamespace(
            status=status, address=address, checkout_url=None, checkout_expires_at=None
        )
    )


def test_wait_until_ready_waits_for_active_address(monkeypatch):
    async def run():
        retrieve = AsyncMock(
            side_effect=[_data("provisioning"), _data("active", "ready@example.test")]
        )
        monkeypatch.setattr(Mailboxes, "retrieve", retrieve)
        monkeypatch.setattr(mailbox_cli, "READY_POLL_SECONDS", 0)
        await mailbox_cli._wait_until_ready("mailbox")
        assert retrieve.await_count == 2

    asyncio.run(run())


def test_wait_until_ready_timeout_keeps_the_mailbox(monkeypatch):
    async def run():
        monkeypatch.setattr(
            Mailboxes, "retrieve", AsyncMock(return_value=_data("active"))
        )
        monkeypatch.setattr(mailbox_cli, "READY_TIMEOUT", 0.01)
        monkeypatch.setattr(mailbox_cli, "READY_POLL_SECONDS", 0.001)
        delete = AsyncMock()
        monkeypatch.setattr(Mailboxes, "delete", delete)
        with pytest.raises(TimeoutError, match="mailbox-id"):
            await mailbox_cli._wait_until_ready("mailbox-id")
        delete.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("status", ["failed", "archived"])
def test_terminal_mailbox_does_not_wait(monkeypatch, status):
    async def run():
        retrieve = AsyncMock(return_value=_data(status))
        monkeypatch.setattr(Mailboxes, "retrieve", retrieve)
        with pytest.raises(RuntimeError, match=status):
            await mailbox_cli._wait_until_ready("mailbox")
        retrieve.assert_awaited_once()

    asyncio.run(run())


def test_buy_mailbox_pays_in_the_browser_then_waits_for_the_address(monkeypatch):
    async def run():
        create = AsyncMock(return_value=SimpleNamespace(data=SimpleNamespace(id="box")))
        ready = AsyncMock()
        monkeypatch.setattr(Mailboxes, "create", create)
        monkeypatch.setattr(mailbox_cli, "_wait_until_ready", ready)
        assert await mailbox_cli._buy_mailbox("rent", 30) == "box"
        create.assert_awaited_once_with(
            billing_preference="rent", checkout="browser", payment_timeout=30
        )
        ready.assert_awaited_once_with("box")

    asyncio.run(run())


@pytest.mark.parametrize(
    ("capacity", "expected"),
    [
        (SimpleNamespace(status="included", remaining=2), 2),
        (SimpleNamespace(status="unlimited", remaining=None), None),
        (SimpleNamespace(status="not_included", remaining=7), 0),
    ],
    ids=["limited", "unlimited", "not-included"],
)
def test_included_remaining_reads_capacity_without_reserving(
    monkeypatch, capacity, expected
):
    monkeypatch.setattr(
        Mailboxes, "capacity", AsyncMock(return_value=SimpleNamespace(data=capacity))
    )
    assert asyncio.run(mailbox_cli._included_remaining()) == expected


def test_conflicting_number_purchase_reports_pending_checkout():
    async def run():
        request = httpx.Request("POST", "https://example.test/numbers")
        response = httpx.Response(409, request=request)
        error = APIStatusError(
            "conflict", response=response, body={"code": "purchase_in_progress"}
        )
        pending = SimpleNamespace(
            id="pending-id",
            country_code="US",
            label="work",
            state="awaiting_payment",
            checkout_url="https://checkout.test/pay",
            created_at=None,
        )
        sdk = SimpleNamespace(
            numbers=SimpleNamespace(
                create=AsyncMock(side_effect=error),
                list=AsyncMock(
                    return_value=SimpleNamespace(
                        items=[pending], pagination=SimpleNamespace(has_next=False)
                    )
                ),
            )
        )
        with pytest.raises(PurchaseInProgress) as caught:
            await numbers.Numbers(client=sdk).create(country="US", label="work")
        assert caught.value.resource_id == "pending-id"
        assert caught.value.checkout.url == "https://checkout.test/pay"

    asyncio.run(run())


def _bound_mailbox(monkeypatch, wait):
    from mobilerun_sdk.sdk import AsyncMailboxManager

    opened = AsyncMock(return_value=SimpleNamespace(wait_for_otp=wait))
    monkeypatch.setenv("MOBILERUN_API_KEY", "test")
    monkeypatch.setattr(AsyncMailboxManager, "get", opened)
    return opened


def test_cli_code_waits_on_the_mailbox_bound_by_id(monkeypatch):
    from mobilerun_sdk.types.mailbox_otp_response import Data

    wait = AsyncMock(return_value=Data.model_construct(code="012345"))
    opened = _bound_mailbox(monkeypatch, wait)
    code = asyncio.run(Mailboxes().wait_for_otp("box-1", "Example", 7))
    assert code == "012345"
    opened.assert_awaited_once_with("box-1")
    wait.assert_awaited_once_with(sender="Example", timeout=7)


def test_cli_code_reports_a_missing_mailbox(monkeypatch):
    from mobilerun_sdk import NotFoundError

    opened = _bound_mailbox(monkeypatch, AsyncMock())
    opened.side_effect = NotFoundError(
        "missing",
        response=httpx.Response(
            404, request=httpx.Request("GET", "https://example.invalid")
        ),
        body=None,
    )
    result = CliRunner().invoke(cli, ["mailbox", "code", "box-1"])
    assert result.exit_code == 1
    assert "Mailbox box-1 not found" in result.output


def test_sdk_shaped_mailbox_is_bought_then_waits_until_ready(monkeypatch):
    from mobilerun_sdk.types.mailbox_create_response import MailboxCreateResponse
    from mobilerun_sdk.types.mailbox_retrieve_response import MailboxRetrieveResponse

    async def run():
        data = {
            "id": "box",
            "address": None,
            "billingMode": "rent",
            "cancelAtPeriodEnd": False,
            "createdAt": "2026-01-01T00:00:00Z",
            "inboundMessages": {"exhausted": False, "included": 10, "used": 0},
            "provider": "matix",
            "status": "provisioning",
        }
        created = MailboxCreateResponse.model_validate({"data": data})
        provisioning = MailboxRetrieveResponse.model_validate({"data": data})
        ready = MailboxRetrieveResponse.model_validate(
            {"data": {**data, "status": "active", "address": "test@example.com"}}
        )
        sdk = SimpleNamespace(
            mailboxes=SimpleNamespace(
                create=AsyncMock(return_value=created),
                retrieve=AsyncMock(side_effect=[provisioning, ready]),
            )
        )
        monkeypatch.setattr(mailbox_cli, "READY_POLL_SECONDS", 0)
        monkeypatch.setattr(
            mailbox_cli, "Mailboxes", lambda: Mailboxes(client=sdk), raising=True
        )
        mailbox_id = await mailbox_cli._buy_mailbox(None, 5)
        assert mailbox_id == "box"
        assert sdk.mailboxes.retrieve.await_count == 2

    asyncio.run(run())


@pytest.mark.parametrize("ambiguous", [False, True])
def test_pending_lookup_paginates_and_rejects_ambiguity(ambiguous):
    from mobilerun.errors import CloudConflict

    async def run():
        response = httpx.Response(
            409, request=httpx.Request("POST", "https://example.test")
        )
        error = APIStatusError(
            "conflict", response=response, body={"code": "purchase_in_progress"}
        )
        pending = SimpleNamespace(
            id="pending",
            state="awaiting_payment",
            label=None,
            checkout_url="https://checkout.test",
        )
        first = [pending] if ambiguous else []
        sdk = SimpleNamespace(
            numbers=SimpleNamespace(
                create=AsyncMock(side_effect=error),
                list=AsyncMock(
                    side_effect=[
                        SimpleNamespace(
                            items=first, pagination=SimpleNamespace(has_next=True)
                        ),
                        SimpleNamespace(
                            items=[pending], pagination=SimpleNamespace(has_next=False)
                        ),
                    ]
                ),
            )
        )
        with pytest.raises(
            CloudConflict if ambiguous else PurchaseInProgress
        ) as caught:
            await numbers.Numbers(client=sdk).create()
        if ambiguous:
            assert not isinstance(caught.value, PurchaseInProgress)
        else:
            assert caught.value.resource_id == "pending"
        assert sdk.numbers.list.await_count == 2

    asyncio.run(run())


def test_payment_failure_does_not_disclose_server_text():
    from mobilerun.clients.cloud.billing.checkout import PaymentFlow
    from mobilerun.errors import CloudError
    from mobilerun.models.checkout import PaymentSnapshot

    async def run():
        adapter = PaymentFlow(
            "phone",
            "id",
            AsyncMock(return_value=PaymentSnapshot("server-secret-canary")),
        )
        with pytest.raises(CloudError) as caught:
            await adapter.wait_until_active()
        assert "server-secret-canary" not in str(caught.value)
        assert caught.value.status == "server-secret-canary"

    asyncio.run(run())


def test_cloud_error_drops_server_request_id_and_shows_server_reason():
    from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper

    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.test"),
        headers={"x-request-id": "support-request-id"},
    )
    sdk_error = APIStatusError(
        "server-secret-canary",
        response=response,
        body={"message": "server-secret-canary"},
    )
    error = CloudErrorMapper.from_exception(sdk_error, "Numbers.create")
    assert error.request_id is None and "support-request-id" not in str(error)
    assert error.server_reason == "server-secret-canary"


def test_invalid_mailbox_id_never_reaches_sdk(monkeypatch):
    from mobilerun.errors.base import InvalidParameter

    opened = _bound_mailbox(monkeypatch, AsyncMock())
    with pytest.raises(InvalidParameter):
        asyncio.run(Mailboxes().wait_for_otp(" ", None, 1))
    opened.assert_not_awaited()


@pytest.mark.anyio
async def test_mailbox_sdk_pages_return_original_rows_in_order():
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.types.mailbox_list_response import Item as MailboxRow

    requests = []

    def respond(request):
        requests.append(dict(request.url.params))
        page = int(request.url.params["page"])
        return httpx.Response(
            200,
            json={
                "items": [{"id": f"box-{page}", "address": f"box{page}@example.test"}],
                "pagination": {
                    "page": page,
                    "pages": 2,
                    "hasNext": page == 1,
                    "pageSize": 100,
                    "total": 2,
                    "hasPrev": page == 2,
                },
            },
        )

    async with AsyncMobilerun(
        api_key="offline",
        base_url="https://example.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        rows = await Mailboxes(client=client).list()
        assert not client.is_closed()
    assert all(isinstance(row, MailboxRow) for row in rows)
    assert [row.id for row in rows] == ["box-1", "box-2"]
    assert requests == [{"page": str(i), "pageSize": "100"} for i in (1, 2)]


async def _pending_mailbox(retrieve):
    from mobilerun.errors import PaymentRequired

    pending = _data("awaiting_payment")
    pending.data.id = "box"
    pending.data.checkout_url = "https://checkout.test"
    api = SimpleNamespace(
        create=AsyncMock(return_value=pending), retrieve=retrieve, delete=AsyncMock()
    )
    with pytest.raises(PaymentRequired) as caught:
        await Mailboxes(client=SimpleNamespace(mailboxes=api)).create()
    return caught.value, api


@pytest.mark.anyio
async def test_resume_waits_for_active_address(monkeypatch):
    from mobilerun.clients.cloud.billing.checkout import PaymentFlow

    timeouts = []
    wait = PaymentFlow.wait_until_active

    async def record_wait(flow, *, timeout):
        timeouts.append(timeout)
        return await wait(flow, timeout=timeout)

    monkeypatch.setattr(PaymentFlow, "wait_until_active", record_wait)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    error, _ = await _pending_mailbox(
        AsyncMock(
            side_effect=[
                _data("awaiting_payment"),
                _data("active"),
                _data("active", "ready@example.test"),
            ]
        )
    )
    response = await error.wait_until_paid(timeout=5)
    assert response.data.address == "ready@example.test"
    assert timeouts == [5]


@pytest.mark.anyio
async def test_resume_rejects_archived_mailbox():
    from mobilerun.errors import CloudError

    error, _ = await _pending_mailbox(AsyncMock(return_value=_data("archived")))
    with pytest.raises(CloudError) as caught:
        await error.wait_until_paid(timeout=1)
    assert caught.value.status == "archived"


@pytest.mark.anyio
async def test_resume_timeout_keeps_mailbox():
    error, api = await _pending_mailbox(AsyncMock(return_value=_data("active")))
    with pytest.raises(TimeoutError, match="box"):
        await error.wait_until_paid(timeout=0.05)
    api.delete.assert_not_awaited()
