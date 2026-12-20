"""Mailbox history, extension behavior, and readiness of purchased resources."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from mobilerun_sdk.types.mailboxes.message_list_response import (
    Item,
)

from mobilerun.clients.cloud.resources import numbers
from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.core.extensions import ToolInvocationError, compile_tools
from mobilerun.core.mailbox import CloudMailbox, Mailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.errors import PaymentRequired, PurchaseInProgress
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
    handle = (CloudMailbox if kind == "mailbox" else CloudPhoneNumber)(
        client=client, on_checkout=timeout_checkout
    )

    async def run():
        with pytest.raises(TimeoutError):
            await handle
        assert handle.id == "resource-1"
        assert await handle is handle

    asyncio.run(run())
    create.assert_awaited_once()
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
            status=status, address=address, checkout_url=None, checkout_expires_at=None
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
        await CloudMailbox()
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
        with pytest.raises(RuntimeError, match="archived"):
            await error.wait_until_paid(timeout=1)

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
                        status="active",
                        address="test@example.com",
                        checkout_url=None,
                        checkout_expires_at=None,
                    )
                )
            ),
        )
        box = await CloudMailbox()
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
            state="active",
            checkout_url=None,
            phone_number="+15550000000",
            device_binding=None,
        )
        monkeypatch.setattr(
            numbers.Numbers,
            "retrieve",
            AsyncMock(return_value=SimpleNamespace(data=data)),
        )
        delete = AsyncMock()
        monkeypatch.setattr(numbers.Numbers, "delete", delete)
        callback = AsyncMock()
        number = await CloudPhoneNumber(on_checkout=callback)
        assert number.id == "pending-id"
        assert number.resumed_existing
        callback.assert_awaited_once_with(checkout)
        await number.close()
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
            await CloudPhoneNumber(on_checkout=slow, payment_timeout=0.001)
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
            await CloudMailbox(ready_timeout=0.001)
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
        mailbox = await CloudMailbox(client=sdk, ready_timeout=1)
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
        with pytest.raises(RuntimeError, match=status):
            await CloudMailbox(ready_timeout=1)

    asyncio.run(run())


def test_resuming_without_checkout_raises_typed_conflict(monkeypatch):
    async def run():
        monkeypatch.setattr(
            numbers.Numbers,
            "create",
            AsyncMock(side_effect=PurchaseInProgress("pending", None)),
        )
        with pytest.raises(PurchaseInProgress):
            await CloudPhoneNumber(checkout="print")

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
            await CloudPhoneNumber(on_checkout=callback)
        delete.assert_not_awaited()

    asyncio.run(run())


def test_mailbox_imports_are_the_public_extension_classes():
    from mobilerun.core.mailbox.base import Mailbox as Base
    from mobilerun.core.mailbox.cloud import CloudMailbox as Cloud

    assert Mailbox is Base
    assert CloudMailbox is Cloud
    assert issubclass(Cloud, Base)


@pytest.mark.anyio
@pytest.mark.parametrize("resource", [CloudMailbox, CloudPhoneNumber])
@pytest.mark.parametrize(
    ("api_key", "base_url"), [("ignored", None), (None, "https://ignored.test")]
)
async def test_borrowed_client_wins_over_connection_options(
    resource: type[CloudMailbox] | type[CloudPhoneNumber],
    api_key: str | None,
    base_url: str | None,
) -> None:
    import httpx
    from mobilerun_sdk import AsyncMobilerun

    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.host)
        row = {"id": "existing"}
        if resource is CloudMailbox:
            row["address"] = "a@example.test"
        else:
            row["phoneNumber"] = "+123"
        return httpx.Response(
            200,
            json={
                "items": [row],
                "pagination": {"page": 1, "pages": 1, "hasNext": False},
            },
        )

    async with AsyncMobilerun(
        api_key="fixture",
        base_url="https://borrowed.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        with pytest.warns(DeprecationWarning, match="client") as direct:
            handle = resource(
                "existing", client=client, api_key=api_key, base_url=base_url
            )
        assert len(direct) == 1
        await handle.close()
        with pytest.warns(DeprecationWarning, match="client") as listing:
            rows = await resource.list(
                client=client, api_key=api_key, base_url=base_url
            )
        assert len(listing) == 1
        assert [row.id for row in rows] == ["existing"]
        await rows[0].close()
        assert not client.is_closed()
    assert requests == ["borrowed.test"]
