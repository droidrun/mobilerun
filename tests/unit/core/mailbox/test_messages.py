"""Mailbox history, extension behavior, and readiness of purchased resources."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import APIStatusError
from mobilerun_sdk.types.mailboxes.message_list_response import (
    Item,
    MessageListResponse,
)

from mobilerun.cli.app import cli
from mobilerun.clients.cloud.resources import numbers
from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.core.extensions import ToolInvocationError, compile_tools
from mobilerun.core.mailbox import CloudMailbox, Mailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.errors import CloudAPIError, PaymentRequired, PurchaseInProgress
from mobilerun.models.checkout import Checkout


@pytest.mark.parametrize("kind", ["mailbox", "number"])
def test_checkout_timeout_preserves_created_resource_for_retry(kind):
    async def timeout_checkout(_checkout):
        raise TimeoutError("checkout timed out")

    pending = SimpleNamespace(
        id="resource-1",
        number_id="resource-1",
        status="pending_payment",
        state="pending_payment",
        checkout_url="https://example.test/pay",
        checkout_expires_at=None,
        address=None,
    )
    active = SimpleNamespace(
        id="resource-1",
        number_id="resource-1",
        status="active",
        state="active",
        checkout_url=None,
        checkout_expires_at=None,
        address="a@example.test",
        phone_number="+123",
        device_binding=None,
        country_code=None,
        label=None,
    )
    create = AsyncMock(return_value=SimpleNamespace(data=pending))
    retrieve = AsyncMock(return_value=SimpleNamespace(data=active))
    client = SimpleNamespace(
        **{
            ("mailboxes" if kind == "mailbox" else "numbers"): SimpleNamespace(
                create=create, retrieve=retrieve
            )
        }
    )

    async def run():
        with pytest.raises(TimeoutError, match="resource-1"):
            if kind == "mailbox":
                await CloudMailbox.create(client=client, on_checkout=timeout_checkout)
            else:
                await CloudPhoneNumber.create(
                    client=client, on_checkout=timeout_checkout
                )
        if kind != "mailbox":
            assert (
                await CloudPhoneNumber.get("resource-1", client=client)
            ).phone_number == "+123"

    asyncio.run(run())
    create.assert_awaited_once()
    if kind != "mailbox":
        retrieve.assert_awaited()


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


def test_local_mailbox_has_no_default_context_and_can_be_closed_explicitly():
    class LocalMailbox(Mailbox):
        @property
        def address(self):
            return "local@example.test"

        async def wait_for_code(self, *, sender=None, timeout=60, after=None):
            return "123456"

        async def on_close(self):
            closed.append(True)

    closed = []

    async def run():
        mailbox = LocalMailbox()
        assert await mailbox.context() == ()
        assert not hasattr(mailbox, "__aexit__")
        await mailbox.close()

    asyncio.run(run())
    assert closed == [True]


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
    assert listing.await_args_list[1].kwargs["cursor"] == "next"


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


def test_standalone_mailbox_tools_return_code_only_to_caller(caplog):
    async def run():
        mailbox = CloudMailbox("id")
        mailbox._address = "test@example.com"
        tools = {tool.name: tool for tool in compile_tools([mailbox])}
        assert set(tools) == {"email.messages", "email.wait_for_code"}
        with patch(
            "mobilerun.clients.cloud.resources.mailboxes.Mailboxes.otp",
            AsyncMock(
                return_value=SimpleNamespace(data=SimpleNamespace(code="482913"))
            ),
        ):
            assert await mailbox.wait_for_code() == "482913"
            assert await tools["email.wait_for_code"].invoke({}) == "482913"
        with patch.object(Mailboxes, "messages", AsyncMock(return_value=[message()])):
            history = await tools["email.messages"].invoke({})
        assert isinstance(history, list) and history[0]["id"] == "msg-1"
        assert "test@example.com" in repr(await mailbox.context())
        assert "482913" not in repr(await mailbox.context()) + caplog.text
        await mailbox.close()

    asyncio.run(run())


def test_mailbox_tool_error_does_not_expose_provider_code(caplog):
    async def run():
        mailbox = CloudMailbox("id", name="inbox")
        tool = next(
            t for t in compile_tools([mailbox]) if t.name == "inbox.wait_for_code"
        )
        with patch.object(
            Mailboxes, "otp", AsyncMock(side_effect=RuntimeError("482913"))
        ):
            with pytest.raises(ToolInvocationError) as caught:
                await tool.invoke({})
        assert caught.value.__context__ is None
        assert "482913" not in str(caught.value) + caplog.text

    asyncio.run(run())


def test_closed_mailbox_rejects_precompiled_tools():
    async def run():
        mailbox = CloudMailbox("id")
        tools = {tool.name: tool for tool in compile_tools([mailbox])}
        await mailbox.close()
        with patch.object(
            Mailboxes, "otp", AsyncMock(return_value=SimpleNamespace(data=None))
        ) as otp:
            with pytest.raises(ToolInvocationError):
                await tools["email.wait_for_code"].invoke({"timeout": 0.01})
            otp.assert_not_awaited()

    asyncio.run(run())


def _data(status, address=None):
    return SimpleNamespace(
        data=SimpleNamespace(
            id="mailbox-id",
            status=status,
            address=address,
            checkout_url=None,
            checkout_expires_at=None,
        )
    )


async def _payment_error(monkeypatch):
    checkout = Checkout("https://checkout.test", None, "mailbox", "mailbox-id")
    monkeypatch.setattr(
        Mailboxes,
        "create",
        AsyncMock(side_effect=PaymentRequired(checkout, AsyncMock())),
    )
    with pytest.raises(PaymentRequired) as caught:
        await CloudMailbox.create()
    return caught.value


def test_resume_waits_for_active_address(monkeypatch):
    async def run():
        error = await _payment_error(monkeypatch)
        retrieve = AsyncMock(
            side_effect=[_data("active"), _data("active", "ready@example.test")]
        )
        monkeypatch.setattr(Mailboxes, "retrieve", retrieve)
        result = await error.wait_until_paid(timeout=2)
        assert result.address == "ready@example.test"
        assert retrieve.await_count == 2

    asyncio.run(run())


def test_resume_timeout_keeps_mailbox(monkeypatch):
    async def run():
        error = await _payment_error(monkeypatch)
        monkeypatch.setattr(
            Mailboxes, "retrieve", AsyncMock(return_value=_data("active"))
        )
        delete = AsyncMock()
        monkeypatch.setattr(Mailboxes, "delete", delete)
        with pytest.raises(TimeoutError, match="mailbox-id"):
            await error.wait_until_paid(timeout=0.01)
        delete.assert_not_awaited()

    asyncio.run(run())


def test_resume_terminal_state_is_clear(monkeypatch):
    async def run():
        error = await _payment_error(monkeypatch)
        monkeypatch.setattr(
            Mailboxes, "retrieve", AsyncMock(return_value=_data("archived"))
        )
        with pytest.raises(CloudAPIError) as caught:
            await error.wait_until_paid(timeout=1)
        assert caught.value.code == "payment_failed"
        assert caught.value.status == "archived"

    asyncio.run(run())


def test_resume_payment_and_address_share_one_timeout(monkeypatch):
    async def run():
        error = await _payment_error(monkeypatch)
        states = iter([_data("awaiting_payment"), _data("active")])

        async def retrieve_mailbox(mailbox_id):
            return next(states, _data("active"))

        retrieve = AsyncMock(side_effect=retrieve_mailbox)
        monkeypatch.setattr(Mailboxes, "retrieve", retrieve)
        started = asyncio.get_running_loop().time()
        with pytest.raises(TimeoutError, match="mailbox-id"):
            await error.wait_until_paid(timeout=2.1)
        assert retrieve.await_count >= 2
        assert asyncio.get_running_loop().time() - started < 2.8

    asyncio.run(run())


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


def test_new_mailbox_waits_for_active_address(monkeypatch):
    async def run():
        monkeypatch.setattr(
            Mailboxes,
            "create",
            AsyncMock(
                return_value=SimpleNamespace(
                    data=SimpleNamespace(
                        id="mailbox",
                        status="provisioning",
                        address=None,
                        checkout_url=None,
                    )
                )
            ),
        )
        monkeypatch.setattr(
            Mailboxes,
            "retrieve",
            AsyncMock(
                return_value=SimpleNamespace(
                    data=SimpleNamespace(
                        id="mailbox",
                        status="active",
                        address="test@example.com",
                        checkout_url=None,
                        checkout_expires_at=None,
                    )
                )
            ),
        )
        box = await CloudMailbox.create()
        assert box.address == "test@example.com"

    asyncio.run(run())


def test_number_resumes_existing_purchase_without_deleting(monkeypatch):
    async def run():
        checkout = Checkout(
            "https://checkout.test/pay", None, "phone number", "pending-id"
        )
        monkeypatch.setattr(
            numbers.Numbers,
            "create",
            AsyncMock(side_effect=PurchaseInProgress("pending-id", checkout)),
        )
        data = SimpleNamespace(
            id="pending-id",
            state="active",
            checkout_url=None,
            phone_number="+15550000000",
            device_binding=None,
            label=None,
            country_code="US",
        )
        monkeypatch.setattr(
            numbers.Numbers,
            "retrieve",
            AsyncMock(return_value=SimpleNamespace(data=data)),
        )
        delete = AsyncMock()
        monkeypatch.setattr(numbers.Numbers, "delete", delete)
        callback = AsyncMock()
        number = await CloudPhoneNumber.create(on_checkout=callback)
        assert number.id == "pending-id"
        callback.assert_awaited_once_with(checkout)
        delete.assert_not_awaited()

    asyncio.run(run())


def test_resumed_number_timeout_does_not_delete(monkeypatch):
    async def run():
        checkout = Checkout(
            "https://checkout.test/pay", None, "phone number", "pending-id"
        )
        monkeypatch.setattr(
            numbers.Numbers,
            "create",
            AsyncMock(side_effect=PurchaseInProgress("pending-id", checkout)),
        )
        delete = AsyncMock()
        monkeypatch.setattr(numbers.Numbers, "delete", delete)

        async def slow(_checkout):
            await asyncio.sleep(1)

        with pytest.raises(TimeoutError):
            await CloudPhoneNumber.create(on_checkout=slow, payment_timeout=0.001)
        delete.assert_not_awaited()

    asyncio.run(run())


def test_mailbox_readiness_timeout_preserves_resource(monkeypatch):
    async def run():
        data = SimpleNamespace(
            id="mailbox", status="provisioning", address=None, checkout_url=None
        )
        monkeypatch.setattr(
            Mailboxes, "create", AsyncMock(return_value=SimpleNamespace(data=data))
        )
        monkeypatch.setattr(
            Mailboxes, "retrieve", AsyncMock(return_value=SimpleNamespace(data=data))
        )
        delete = AsyncMock()
        monkeypatch.setattr(Mailboxes, "delete", delete)
        with pytest.raises(TimeoutError, match="mailbox"):
            await CloudMailbox.create(payment_timeout=0.001)
        delete.assert_not_awaited()

    asyncio.run(run())


def test_sdk_shaped_mailbox_waits_then_reads_otp():
    from mobilerun_sdk.types.mailbox_create_response import MailboxCreateResponse
    from mobilerun_sdk.types.mailbox_otp_response import MailboxOtpResponse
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
        ready = MailboxRetrieveResponse.model_validate(
            {"data": {**data, "status": "active", "address": "test@example.com"}}
        )
        otp = MailboxOtpResponse.model_validate(
            {
                "data": {
                    "code": "012345",
                    "confidence": "high",
                    "messageId": "msg",
                    "receivedAt": "2026-01-01T00:00:01Z",
                }
            }
        )
        sdk = SimpleNamespace(
            mailboxes=SimpleNamespace(
                create=AsyncMock(return_value=created),
                retrieve=AsyncMock(return_value=ready),
                otp=AsyncMock(return_value=otp),
            )
        )
        product = await CloudMailbox.create(client=sdk, payment_timeout=1)
        mailbox = await CloudMailbox(product.id, client=sdk)
        assert await mailbox.wait_for_code(timeout=1) == "012345"

    asyncio.run(run())


@pytest.mark.parametrize("status", ["failed", "archived"])
def test_terminal_mailbox_does_not_wait(monkeypatch, status):
    async def run():
        data = SimpleNamespace(
            id="mailbox", status=status, address=None, checkout_url=None
        )
        monkeypatch.setattr(
            Mailboxes, "create", AsyncMock(return_value=SimpleNamespace(data=data))
        )
        monkeypatch.setattr(
            Mailboxes, "retrieve", AsyncMock(return_value=SimpleNamespace(data=data))
        )
        with pytest.raises(CloudAPIError) as caught:
            await CloudMailbox.create(payment_timeout=1)
        assert caught.value.code == "payment_failed"
        assert caught.value.status == status

    asyncio.run(run())


def test_terminal_number_without_checkout_raises_payment_failure(monkeypatch):
    async def run():
        monkeypatch.setattr(
            numbers.Numbers,
            "create",
            AsyncMock(side_effect=PurchaseInProgress("pending", None)),
        )
        monkeypatch.setattr(
            numbers.Numbers,
            "retrieve",
            AsyncMock(
                return_value=SimpleNamespace(
                    data=SimpleNamespace(
                        id="pending",
                        state="failed",
                        checkout_url=None,
                        phone_number=None,
                        country_code=None,
                        label=None,
                        device_binding=None,
                    )
                )
            ),
        )
        from mobilerun.errors import CloudAPIError

        with pytest.raises(CloudAPIError) as caught:
            await CloudPhoneNumber.create(checkout="print")
        assert caught.value.code == "payment_failed"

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


def test_cancelled_resume_does_not_delete(monkeypatch):
    async def run():
        checkout = Checkout("https://checkout.test", None, "phone number", "pending")
        monkeypatch.setattr(
            numbers.Numbers,
            "create",
            AsyncMock(side_effect=PurchaseInProgress("pending", checkout)),
        )
        delete = AsyncMock()
        monkeypatch.setattr(numbers.Numbers, "delete", delete)
        callback = AsyncMock(side_effect=asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            await CloudPhoneNumber.create(on_checkout=callback)
        delete.assert_not_awaited()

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
