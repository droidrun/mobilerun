"""Checkout privacy and billing status contracts."""

from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud.billing.payment_flow import PaymentFlow
from mobilerun.errors import CloudError
from mobilerun.models.checkout import Checkout, PaymentSnapshot


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["billing_error", "archived"])
async def test_checkout_returns_definite_mailbox_failure(status):
    from types import SimpleNamespace

    from mobilerun_core import AsyncMobilerun

    from mobilerun.clients.cloud.billing.checkout import checkout
    from mobilerun.errors import PaymentOutcomeUnknown

    row = SimpleNamespace(id="m1", status=status, address=None)
    sdk = SimpleNamespace(
        mailboxes=SimpleNamespace(
            retrieve=AsyncMock(return_value=SimpleNamespace(data=row))
        )
    )
    async with AsyncMobilerun(client=sdk) as run:
        handle = await run.mailboxes.connect("m1")
        with pytest.raises(CloudError) as caught:
            await checkout(run, handle, timeout=1)
    assert not isinstance(caught.value, PaymentOutcomeUnknown)
    assert caught.value.resource_id == "m1"
    assert caught.value.code == "payment_failed"


@pytest.mark.anyio
async def test_known_terminal_handle_needs_no_additional_network_read():
    from types import SimpleNamespace

    from mobilerun_core import AsyncMobilerun

    from mobilerun.clients.cloud.billing.checkout import checkout

    row = SimpleNamespace(id="m1", status="archived", address=None)
    retrieve = AsyncMock(
        side_effect=[SimpleNamespace(data=row), RuntimeError("network")]
    )
    async with AsyncMobilerun(
        client=SimpleNamespace(mailboxes=SimpleNamespace(retrieve=retrieve))
    ) as run:
        handle = await run.mailboxes.connect("m1")
        with pytest.raises(CloudError) as caught:
            await checkout(run, handle)
    assert caught.value.code == "payment_failed"
    retrieve.assert_awaited_once()


@pytest.mark.parametrize(
    "value",
    [
        Checkout("https://secret.test/token", None, "mailbox", "m1"),
        PaymentSnapshot("awaiting_payment", "https://secret.test/token"),
    ],
)
def test_checkout_url_is_not_in_repr(value):
    assert "secret.test" not in repr(value)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status", ["billing_error", "archived", "failed", "expired", "error", "ended"]
)
async def test_terminal_payment_state_is_definite_and_has_id(status):
    flow = PaymentFlow("mailbox", "m1", AsyncMock(return_value=PaymentSnapshot(status)))
    with pytest.raises(CloudError) as caught:
        await flow.wait_until_active(timeout=1)
    assert caught.value.code == "payment_failed"
    assert caught.value.resource_id == "m1"


@pytest.mark.anyio
async def test_lost_create_response_says_to_check_inventory():
    import httpx
    from mobilerun_sdk import APIConnectionError

    from mobilerun.clients.cloud.billing.checkout import checkout

    async def create():
        raise APIConnectionError(request=httpx.Request("POST", "https://example.test"))

    with pytest.raises(APIConnectionError) as caught:
        await checkout(None, create())
    assert "check inventory before retrying" in " ".join(caught.value.__notes__)


@pytest.mark.anyio
async def test_create_error_keeps_core_receipt_note():
    import httpx
    from mobilerun_sdk import APIConnectionError

    from mobilerun.clients.cloud.billing.checkout import checkout

    async def create():
        error = APIConnectionError(
            request=httpx.Request("POST", "https://example.test")
        )
        error.add_note("Created cloud resource ID: m1")
        raise error

    with pytest.raises(APIConnectionError) as caught:
        await checkout(None, create())
    assert caught.value.__notes__ == ["Created cloud resource ID: m1"]


@pytest.mark.anyio
async def test_proxy_checkout_conflict_is_definite_with_id():
    from types import SimpleNamespace

    import httpx
    from mobilerun_core import AsyncMobilerun
    from mobilerun_sdk import APIStatusError

    from mobilerun.clients.cloud.billing.checkout import checkout

    row = SimpleNamespace(
        id="p1",
        name="proxy",
        country="us",
        type="residential",
        status="pending_payment",
    )
    response = httpx.Response(409, request=httpx.Request("POST", "https://secret.test"))
    endpoint = SimpleNamespace(
        retrieve=AsyncMock(return_value=row),
        checkout=AsyncMock(
            side_effect=APIStatusError("secret", response=response, body={})
        ),
    )
    sdk = SimpleNamespace(connect=SimpleNamespace(proxies=endpoint))
    async with AsyncMobilerun(client=sdk) as run:
        handle = await run.proxies.connect("p1")
        with pytest.raises(APIStatusError) as caught:
            await checkout(run, handle)
    assert caught.value.status_code == 409


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("family", "usable_status", "other_status"),
    [
        ("mailboxes", "cancel_scheduled", "cancelling"),
        ("phone_numbers", "cancel_scheduled", "cancelling"),
        ("proxies", "cancelling", "cancel_scheduled"),
    ],
)
@pytest.mark.parametrize("usable", [True, False])
async def test_checkout_uses_family_specific_cancellation_status(
    family, usable_status, other_status, usable
):
    from types import SimpleNamespace

    from mobilerun_core import AsyncMobilerun

    from mobilerun.clients.cloud.billing.checkout import checkout
    from mobilerun.errors import PaymentOutcomeUnknown

    status = usable_status if usable else other_status
    if family == "mailboxes":
        row = SimpleNamespace(
            data=SimpleNamespace(
                id="r1",
                address="a@example.test",
                status=status,
            )
        )
    elif family == "phone_numbers":
        row = SimpleNamespace(
            data=SimpleNamespace(
                id="r1",
                state=status,
                phone_number="+15550100",
                country_code="US",
                label=None,
                device_binding=None,
            )
        )
    else:
        row = SimpleNamespace(
            id="r1",
            name="proxy",
            country="us",
            type="residential",
            status=status,
        )
    endpoint = SimpleNamespace(
        retrieve=AsyncMock(return_value=row), checkout=AsyncMock()
    )
    sdk = SimpleNamespace(
        **{
            "mailboxes": {"mailboxes": endpoint},
            "phone_numbers": {"numbers": endpoint},
            "proxies": {"connect": SimpleNamespace(proxies=endpoint)},
        }[family]
    )
    async with AsyncMobilerun(client=sdk) as run:
        handle = await getattr(run, family).connect("r1")
        if usable:
            assert await checkout(run, handle) is handle
        else:
            with pytest.raises(PaymentOutcomeUnknown) as caught:
                await checkout(run, handle)
            assert caught.value.resource_id == "r1"
    endpoint.checkout.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status", ["pending_connection", "connection_expired", "connection_removed"]
)
async def test_mailbox_connection_states_are_not_rental_checkout(status):
    from types import SimpleNamespace

    from mobilerun_core import AsyncMobilerun

    from mobilerun.clients.cloud.billing.checkout import checkout

    row = SimpleNamespace(id="m1", status=status, address=None)
    retrieve = AsyncMock(return_value=SimpleNamespace(data=row))
    async with AsyncMobilerun(
        client=SimpleNamespace(mailboxes=SimpleNamespace(retrieve=retrieve))
    ) as run:
        handle = await run.mailboxes.connect("m1")
        assert await checkout(run, handle) is handle
    retrieve.assert_awaited_once()


@pytest.mark.anyio
async def test_mailbox_connection_state_during_poll_is_not_a_payment_failure():
    from types import SimpleNamespace

    from mobilerun_core import AsyncMobilerun

    from mobilerun.clients.cloud.billing.checkout import checkout

    rows = [
        SimpleNamespace(data=SimpleNamespace(id="m1", status=status, address=None))
        for status in ("provisioning", "connection_removed")
    ]
    retrieve = AsyncMock(side_effect=rows)
    async with AsyncMobilerun(
        client=SimpleNamespace(mailboxes=SimpleNamespace(retrieve=retrieve))
    ) as run:
        handle = await run.mailboxes.connect("m1")
        result = await checkout(run, handle, timeout=1)
    assert result.status == "connection_removed"


@pytest.mark.anyio
@pytest.mark.parametrize("during_callback", [False, True])
async def test_checkout_cancellation_keeps_one_id_note(monkeypatch, during_callback):
    import asyncio
    from types import SimpleNamespace

    from mobilerun_core import AsyncMobilerun

    from mobilerun.clients.cloud.billing.checkout import checkout

    row = SimpleNamespace(
        id="m1",
        status="awaiting_payment",
        address=None,
        checkout_url="https://secret.test/pay",
        checkout_expires_at=None,
    )
    sdk = SimpleNamespace(
        mailboxes=SimpleNamespace(
            retrieve=AsyncMock(
                side_effect=[
                    SimpleNamespace(data=row),
                    SimpleNamespace(data=row),
                    SimpleNamespace(
                        data=SimpleNamespace(
                            id="m1", status="provisioning", address=None
                        )
                    ),
                ]
            )
        )
    )

    async def on_checkout(_):
        if during_callback:
            raise asyncio.CancelledError()

    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))

    async with AsyncMobilerun(client=sdk) as run:
        handle = await run.mailboxes.connect("m1")
        with pytest.raises(asyncio.CancelledError) as caught:
            await checkout(run, handle, on_checkout=on_checkout)
    assert caught.value.resource_id == "m1"
    assert sum("m1" in note for note in caught.value.__notes__) == 1
    assert "secret.test" not in " ".join(caught.value.__notes__)


@pytest.mark.anyio
async def test_missing_checkout_url_is_polled_until_actionable(monkeypatch):
    import asyncio

    from mobilerun.errors import PaymentRequired

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    retrieve_checkout = AsyncMock(
        side_effect=[
            PaymentSnapshot("awaiting_payment"),
            PaymentSnapshot("awaiting_payment", "https://secret.test/pay"),
        ]
    )
    flow = PaymentFlow("mailbox", "m1", AsyncMock())
    with pytest.raises(PaymentRequired) as caught:
        await flow.wait_for_payment(
            PaymentSnapshot("awaiting_payment"),
            resume=AsyncMock(),
            timeout=1,
            retrieve_checkout=retrieve_checkout,
        )
    assert caught.value.resource_id == "m1"
    assert caught.value.payment_url == "https://secret.test/pay"
    assert "secret.test" not in str(caught.value) + repr(caught.value)
    assert retrieve_checkout.await_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize("resume_status_read_succeeds", [False, True])
async def test_resume_transport_failure_preserves_sdk_error_and_id_note(
    resume_status_read_succeeds,
):
    from types import SimpleNamespace

    import httpx
    from mobilerun_core import AsyncMobilerun
    from mobilerun_sdk import APIConnectionError

    from mobilerun.clients.cloud.billing.checkout import checkout
    from mobilerun.errors import PaymentRequired

    row = SimpleNamespace(
        id="m1",
        status="awaiting_payment",
        address=None,
        checkout_url="https://secret.test/pay",
        checkout_expires_at=None,
    )
    connection = APIConnectionError(
        request=httpx.Request("GET", "https://secret.test/token")
    )
    reads = [SimpleNamespace(data=row)] * (3 if resume_status_read_succeeds else 2)
    retrieve = AsyncMock(side_effect=[*reads, connection])
    async with AsyncMobilerun(
        client=SimpleNamespace(mailboxes=SimpleNamespace(retrieve=retrieve))
    ) as run:
        handle = await run.mailboxes.connect("m1")
        with pytest.raises(PaymentRequired) as required:
            await checkout(run, handle)
        with pytest.raises(APIConnectionError) as caught:
            await required.value.wait_until_paid()
    assert caught.value is connection
    assert sum("m1" in note for note in caught.value.__notes__) == 1
