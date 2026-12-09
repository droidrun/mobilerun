import asyncio

import httpx
import pytest
from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.errors import InvalidParameter, PaymentRequired
from mobilerun.models.checkout import Checkout


@pytest.mark.parametrize("country", ["us", "USA", " U", 12])
def test_number_country_rejected_before_transport(country):
    with pytest.raises(InvalidParameter):
        asyncio.run(Numbers().capacity(country))


@pytest.mark.parametrize("adapter", [Numbers, Mailboxes])
def test_allocation_override_rejected_before_transport(adapter):
    with pytest.raises(InvalidParameter):
        asyncio.run(adapter().create(extra_body={"billingPreference": "rent"}))


@pytest.mark.parametrize("status", ["pending_payment", "provisioning", "active"])
def test_mailbox_create_only_hands_off_checkout_for_payment_status(status):
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        return httpx.Response(
            201,
            json={
                "data": {
                    "id": "box",
                    "address": None,
                    "billingMode": "rent",
                    "cancelAtPeriodEnd": False,
                    "checkoutUrl": "https://example.test/pay",
                    "createdAt": "2026-01-01T00:00:00Z",
                    "inboundMessages": {"exhausted": False, "included": 10, "used": 0},
                    "provider": "matix",
                    "status": status,
                }
            },
        )

    async def create():
        async with AsyncMobilerun(
            api_key="test-key",
            base_url="https://example.test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        ) as sdk:
            return await Mailboxes(client=sdk).create()

    if status == "pending_payment":
        with pytest.raises(PaymentRequired) as exc:
            asyncio.run(create())
        assert exc.value.checkout == Checkout(
            "https://example.test/pay", None, "mailbox", "box"
        )
    else:
        assert asyncio.run(create()).data.status == status
