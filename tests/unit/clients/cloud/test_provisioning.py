"""Cloud account resource provisioning."""

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import APIStatusError

from mobilerun import checkout
from mobilerun.clients.cloud.billing.payment_flow import PaymentFlow
from mobilerun.errors import PaymentOutcomeUnknown
from mobilerun.models.checkout import PaymentSnapshot


def test_checking_proxy_returns_at_provisioning_without_checkout_or_cancel(monkeypatch):
    provisioning = PaymentSnapshot("provisioning")
    retrieve = AsyncMock(side_effect=[provisioning, TimeoutError()])
    callback = AsyncMock()
    adapter = PaymentFlow(
        "Connect proxy", "proxy", retrieve, preparing=frozenset({"checking"})
    )
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    result = asyncio.run(
        adapter.wait_for_payment(
            PaymentSnapshot("checking"),
            resume=AsyncMock(),
            on_checkout=callback,
        )
    )
    assert result == provisioning
    retrieve.assert_awaited_once()
    callback.assert_not_awaited()


@pytest.mark.parametrize("family", ["mailboxes", "phone_numbers"])
def test_create_without_checkout_url_returns_usable_resource(monkeypatch, family):
    def response(state):
        if family == "phone_numbers":
            return NS(
                data=NS(
                    number_id="n",
                    id="n",
                    label=None,
                    country_code="US",
                    device_binding=None,
                    state=state,
                    checkout_url=None,
                    phone_number="+123" if state == "active" else None,
                )
            )
        return NS(
            data=NS(
                id="m",
                status=state,
                checkout_url=None,
                checkout_expires_at=None,
                address="a@example.test" if state == "active" else None,
            )
        )

    states = iter(["provisioning", "active"])
    endpoint = NS(
        create=AsyncMock(return_value=response("awaiting_payment")),
        retrieve=AsyncMock(side_effect=lambda _: response(next(states, "active"))),
        delete=AsyncMock(),
    )
    sdk = NS(numbers=endpoint, mailboxes=endpoint)
    sdk.with_options = Mock(return_value=sdk)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    callback = AsyncMock()

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            pending = getattr(run, family).create()
            product = await checkout(run, pending, on_checkout=callback)
            if family == "mailboxes":
                assert product.address == "a@example.test"
            else:
                assert product.phone_number == "+123"

    asyncio.run(scenario())
    endpoint.create.assert_awaited_once()
    endpoint.delete.assert_not_awaited()
    callback.assert_not_awaited()


@pytest.mark.parametrize("family", ["mailboxes", "phone_numbers"])
@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_checkout_callback_failure_keeps_resource(family, failure):
    url = "https://checkout.test"
    if family == "phone_numbers":
        created = NS(number_id="existing", state="awaiting_payment", checkout_url=url)
        data = NS(
            id="existing",
            state="awaiting_payment",
            checkout_url=url,
            phone_number=None,
            country_code="US",
            label=None,
            device_binding=None,
        )
        sdk_family = "numbers"
    else:
        data = NS(
            id="existing",
            status="awaiting_payment",
            address=None,
            checkout_expires_at=None,
            checkout_url=url,
        )
        created = data
        sdk_family = "mailboxes"
    endpoint = NS(
        create=AsyncMock(return_value=NS(data=created)),
        retrieve=AsyncMock(return_value=NS(data=data)),
        delete=AsyncMock(),
    )
    sdk = NS(**{sdk_family: endpoint})
    sdk.with_options = Mock(return_value=sdk)

    async def scenario(callback):
        async with AsyncMobilerun(client=sdk) as run:
            with pytest.raises(PaymentOutcomeUnknown) as caught:
                await checkout(run, getattr(run, family).create(), on_checkout=callback)
            assert "existing" in str(caught.value) or any(
                "existing" in note for note in getattr(caught.value, "__notes__", ())
            )

    for callback in (Mock(side_effect=failure), AsyncMock(side_effect=failure)):
        endpoint.create.reset_mock()
        asyncio.run(scenario(callback))
        callback.assert_called_once()
        endpoint.create.assert_awaited_once()
    endpoint.delete.assert_not_awaited()


def test_purchase_conflict_never_adopts_or_retries():
    response = httpx.Response(
        409, request=httpx.Request("POST", "https://example.test")
    )
    conflict = APIStatusError(
        "conflict", response=response, body={"code": "purchase_in_progress"}
    )
    endpoint = NS(
        create=AsyncMock(side_effect=conflict),
        retrieve=AsyncMock(),
        delete=AsyncMock(),
        list=AsyncMock(),
    )
    sdk = NS(numbers=endpoint)
    sdk.with_options = Mock(return_value=sdk)
    callback = AsyncMock()

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            with pytest.raises(APIStatusError) as caught:
                await checkout(
                    run,
                    run.phone_numbers.create(country="US", billing_preference="rent"),
                    on_checkout=callback,
                )
            assert caught.value is conflict

    asyncio.run(scenario())
    endpoint.create.assert_awaited_once_with(country="US", billing_preference="rent")
    endpoint.list.assert_not_awaited()
    endpoint.retrieve.assert_not_awaited()
    endpoint.delete.assert_not_awaited()
    callback.assert_not_awaited()
