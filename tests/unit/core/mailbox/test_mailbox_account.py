"""Account operations and resource-bound mailbox behavior."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.core.mailbox import CloudMailbox


def test_mailbox_requires_nonempty_id():
    with pytest.raises((TypeError, ValueError)):
        CloudMailbox()
    with pytest.raises(ValueError):
        CloudMailbox("")


def test_get_mailbox_returns_public_product(monkeypatch):
    from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
    from mobilerun.core.mailbox.account import get_mailbox

    row = SimpleNamespace(id="m1", address="a@example.com", status="active")
    monkeypatch.setattr(
        Mailboxes, "retrieve", AsyncMock(return_value=SimpleNamespace(data=row))
    )
    product = asyncio.run(get_mailbox("m1"))
    assert (product.id, product.address, product.status) == (
        "m1",
        "a@example.com",
        "active",
    )


def test_existing_mailbox_close_does_not_delete(monkeypatch):
    from mobilerun.clients.cloud.resources.mailboxes import Mailboxes

    retrieve = AsyncMock(
        return_value=SimpleNamespace(data=SimpleNamespace(address="a@example.com"))
    )
    delete = AsyncMock()
    monkeypatch.setattr(Mailboxes, "retrieve", retrieve)
    monkeypatch.setattr(Mailboxes, "delete", delete)

    async def run():
        async with CloudMailbox("m1") as mailbox:
            assert mailbox.address == "a@example.com"
        delete.assert_not_awaited()

    asyncio.run(run())


def test_create_waits_for_active_address_without_callback(monkeypatch):
    from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
    from mobilerun.core.mailbox import create_mailbox

    pending = SimpleNamespace(id="m1", status="provisioning", address=None)
    active = SimpleNamespace(id="m1", status="active", address="a@example.com")
    monkeypatch.setattr(
        Mailboxes, "create", AsyncMock(return_value=SimpleNamespace(data=pending))
    )
    monkeypatch.setattr(
        Mailboxes, "retrieve", AsyncMock(return_value=SimpleNamespace(data=active))
    )

    async def run():
        mailbox = await create_mailbox()
        assert isinstance(mailbox, CloudMailbox)
        assert mailbox.address == "a@example.com"
        assert await mailbox is mailbox
        Mailboxes.retrieve.assert_awaited_once_with("m1")

    asyncio.run(run())


def test_creation_timeout_reports_known_id():
    from mobilerun.core.mailbox import create_mailbox

    pending = SimpleNamespace(id="m1", status="provisioning", address=None)

    async def retrieve(mailbox_id):
        await asyncio.sleep(1)

    client = SimpleNamespace(
        mailboxes=SimpleNamespace(
            create=AsyncMock(return_value=SimpleNamespace(data=pending)),
            retrieve=retrieve,
        )
    )
    with pytest.raises(TimeoutError, match="m1"):
        asyncio.run(create_mailbox(client=client, payment_timeout=0.01))


def test_readiness_cloud_error_reports_created_mailbox_id():
    from mobilerun.core.mailbox import create_mailbox
    from mobilerun.errors import CloudAPIError

    pending = SimpleNamespace(id="m1", status="provisioning", address=None)
    create = AsyncMock(return_value=SimpleNamespace(data=pending))
    retrieve = AsyncMock(side_effect=CloudAPIError(status=503))
    client = SimpleNamespace(
        mailboxes=SimpleNamespace(create=create, retrieve=retrieve)
    )
    with pytest.raises(CloudAPIError) as caught:
        asyncio.run(create_mailbox(client=client))
    assert caught.value.status == 503
    assert caught.value.resource_id == "m1"
    assert any("m1" in note and "release" in note for note in caught.value.__notes__)
    create.assert_awaited_once()
    retrieve.assert_awaited_once_with("m1")


def test_cancellation_during_readiness_reports_created_mailbox_id():
    from mobilerun.core.mailbox import create_mailbox

    async def run():
        started = asyncio.Event()
        pending = SimpleNamespace(id="m1", status="provisioning", address=None)

        async def retrieve(mailbox_id):
            assert mailbox_id == "m1"
            started.set()
            await asyncio.Future()

        client = SimpleNamespace(
            mailboxes=SimpleNamespace(
                create=AsyncMock(return_value=SimpleNamespace(data=pending)),
                retrieve=retrieve,
            )
        )
        task = asyncio.create_task(create_mailbox(client=client))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert any("m1" in note for note in getattr(caught.value, "__notes__", ()))

    asyncio.run(run())


def test_tiny_payment_timeout_bounds_checkout_discovery():
    from mobilerun.core.mailbox import create_mailbox

    pending = SimpleNamespace(
        id="m1",
        status="awaiting_payment",
        checkout_url=None,
        checkout_expires_at=None,
        address=None,
    )
    checkout_ready = SimpleNamespace(
        **{**vars(pending), "checkout_url": "https://example.test/checkout"}
    )
    client = SimpleNamespace(
        mailboxes=SimpleNamespace(
            create=AsyncMock(return_value=SimpleNamespace(data=pending)),
            retrieve=AsyncMock(return_value=SimpleNamespace(data=checkout_ready)),
        )
    )

    async def run():
        # A long safety ceiling distinguishes the account timeout from the
        # adapter's first checkout poll, which would take a full second.
        async with asyncio.timeout(0.5):
            with pytest.raises(TimeoutError, match="m1"):
                await create_mailbox(client=client, payment_timeout=0.01)

    asyncio.run(run())


def test_payment_timeout_does_not_cancel_create_post():
    from mobilerun.core.mailbox import create_mailbox

    async def create(**kwargs):
        await asyncio.sleep(0.02)
        return SimpleNamespace(
            data=SimpleNamespace(id="m1", status="active", address="buyer@example.test")
        )

    client = SimpleNamespace(mailboxes=SimpleNamespace(create=create))
    assert asyncio.run(create_mailbox(client=client, payment_timeout=0.001)).id == "m1"


def test_pending_purchase_is_resumable(monkeypatch):
    from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
    from mobilerun.core.mailbox import create_mailbox
    from mobilerun.errors import PaymentRequired
    from mobilerun.models.checkout import Checkout

    checkout = Checkout("https://example.com", None, "mailbox", "m1")
    active = SimpleNamespace(id="m1", status="active", address="a@example.com")

    async def resume(timeout):
        return SimpleNamespace(data=active)

    error = PaymentRequired(checkout, resume)
    monkeypatch.setattr(Mailboxes, "create", AsyncMock(side_effect=error))
    monkeypatch.setattr(
        Mailboxes, "retrieve", AsyncMock(return_value=SimpleNamespace(data=active))
    )

    async def run():
        with pytest.raises(PaymentRequired) as caught:
            await create_mailbox()
        assert caught.value.checkout == checkout
        mailbox = await caught.value.wait_until_paid(1)
        assert isinstance(mailbox, CloudMailbox)
        assert mailbox.address == "a@example.com"
        assert await mailbox is mailbox

    asyncio.run(run())


def test_list_streams_pages_before_requesting_next():
    from mobilerun.core.mailbox import list_mailboxes

    calls = []

    async def list_page(*, page, page_size):
        calls.append(page)
        return SimpleNamespace(
            items=[SimpleNamespace(id=str(page), address=None, status="active")],
            pagination=SimpleNamespace(has_next=page == 1),
        )

    client = SimpleNamespace(mailboxes=SimpleNamespace(list=list_page))

    async def run():
        items = list_mailboxes(client=client)
        assert (await anext(items)).id == "1"
        assert calls == [1]
        assert (await anext(items)).id == "2"
        assert calls == [1, 2]

    asyncio.run(run())


def test_list_sanitizes_adapter_error(monkeypatch):
    from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
    from mobilerun.core.mailbox import list_mailboxes
    from mobilerun.errors import CloudAPIError

    failure = CloudAPIError(status=503)
    failure.__cause__ = RuntimeError("private transport detail")

    async def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(Mailboxes, "list_page", fail, raising=False)

    async def run():
        with pytest.raises(CloudAPIError) as caught:
            await anext(list_mailboxes())
        assert caught.value is failure
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None

    asyncio.run(run())


def test_delete_returns_status_without_exposing_checkout():
    from mobilerun.core.mailbox import delete_mailbox

    delete = AsyncMock(
        return_value=SimpleNamespace(
            data=SimpleNamespace(
                status="cancel_scheduled", checkout_url="https://example.test/checkout"
            )
        )
    )
    client = SimpleNamespace(mailboxes=SimpleNamespace(delete=delete))
    assert asyncio.run(delete_mailbox("m1", client=client)) == "cancel_scheduled"
