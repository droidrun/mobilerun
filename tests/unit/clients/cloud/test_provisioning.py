"""Cloud account resource provisioning."""

import asyncio
import logging
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources import numbers
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber, create_number
from mobilerun.errors import (
    CloudConflict,
    CloudError,
    PurchaseInProgress,
)
from mobilerun.models.checkout import PaymentSnapshot
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.tools.dispatch import tool_dispatch_guard


@pytest.mark.parametrize("guard", ["deny", "allow", None])
def test_direct_sms_send_honors_tool_dispatch_guard(guard):
    send = AsyncMock()
    sdk = NS(numbers=NS(messages=NS(send=send)))
    number = CloudPhoneNumber("existing", client=sdk, name="office")
    seen = []

    def authorize(info):
        seen.append(info)
        if guard == "deny":
            raise PermissionError("SMS disabled")

    with tool_dispatch_guard(authorize) if guard else nullcontext():
        if guard == "deny":
            with pytest.raises(PermissionError, match="SMS disabled"):
                asyncio.run(number.send("+123", "test"))
            send.assert_not_awaited()
        else:
            asyncio.run(number.send("+123", "test"))
            send.assert_awaited_once_with("existing", to="+123", body="test")
    assert seen == ([ToolCallInfo("office.send", "office.send")] if guard else [])


def test_number_waits_for_active_with_configured_timeout(monkeypatch, caplog):
    monkeypatch.setattr(logging.getLogger("mobilerun"), "propagate", True)
    monkeypatch.setenv("MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS", "5")
    retrieve = AsyncMock(
        side_effect=[
            NS(data=NS(state="provisioning", checkout_url=None)),
            NS(data=NS(state="active", phone_number="example", checkout_url=None)),
        ]
    )
    monkeypatch.setattr(numbers.Numbers, "retrieve", retrieve)
    monkeypatch.setattr("mobilerun.core.phone_number.cloud.asyncio.sleep", AsyncMock())
    number = CloudPhoneNumber("id")
    with caplog.at_level("DEBUG", logger="mobilerun.core.phone_number.cloud"):
        assert asyncio.run(number.wait_ready()) is number
    assert number.phone_number == "example"
    assert "provisioning" in caplog.text and "active" in caplog.text


@pytest.mark.parametrize("state", ["failed", "expired", "cancel_scheduled"])
def test_number_wait_rejects_terminal_states(monkeypatch, state):
    monkeypatch.setattr(
        numbers.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state=state, checkout_url=None))),
    )
    with pytest.raises(CloudError) as caught:
        asyncio.run(CloudPhoneNumber("id").wait_ready())
    assert caught.value.status == state


@pytest.mark.parametrize("timeout", [0, -1])
def test_number_wait_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="positive"):
        asyncio.run(CloudPhoneNumber("id").wait_ready(timeout=timeout))


def test_number_wait_explicit_timeout_overrides_setting(monkeypatch):
    monkeypatch.setenv("MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS", "600")
    monkeypatch.setattr(
        numbers.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="provisioning", checkout_url=None))),
    )
    with pytest.raises(TimeoutError, match="0.001s.*provisioning"):
        asyncio.run(CloudPhoneNumber("id").wait_ready(timeout=0.001))


def test_number_wait_timeout_reports_last_state(monkeypatch):
    monkeypatch.setenv("MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS", "0.001")
    monkeypatch.setattr(
        numbers.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="provisioning", checkout_url=None))),
    )
    with pytest.raises(TimeoutError, match="provisioning"):
        asyncio.run(CloudPhoneNumber("id").wait_ready())


@pytest.mark.parametrize("resource", [CloudPhoneNumber, CloudMailbox])
@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_existing_checkout_failure_keeps_resource(resource, failure):
    data = NS(
        status="awaiting_payment",
        state="awaiting_payment",
        address=None,
        phone_number=None,
        device_binding=None,
        checkout_expires_at=None,
        checkout_url="https://checkout.test",
    )
    endpoint = NS(retrieve=AsyncMock(return_value=NS(data=data)), delete=AsyncMock())
    sdk = NS(numbers=endpoint, mailboxes=endpoint)

    async def run():
        with pytest.raises(failure):
            if resource is CloudMailbox:
                from mobilerun.core.mailbox import create_mailbox

                endpoint.create = AsyncMock(
                    return_value=NS(data=NS(id="existing", **vars(data)))
                )
                await create_mailbox(
                    client=sdk, on_checkout=AsyncMock(side_effect=failure)
                )
            else:
                endpoint.create = AsyncMock(
                    return_value=NS(data=NS(number_id="existing", **vars(data)))
                )
                await create_number(
                    client=sdk, on_checkout=AsyncMock(side_effect=failure)
                )
        endpoint.delete.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"label": "work"},
        {"label": "personal", "idempotency_key": "new-request"},
        {"label": "personal", "extra_body": {"label": "work"}},
        {"label": "personal", "extra_query": {"country": "GB"}},
        {"label": "personal", "extra_headers": {"Idempotency-Key": "new-request"}},
    ],
)
def test_pending_purchase_requires_verifiable_identity(options):
    conflict = APIStatusError(
        "conflict",
        response=httpx.Response(
            409, request=httpx.Request("POST", "https://example.test")
        ),
        body={"code": "purchase_in_progress"},
    )
    pending = NS(
        id="pending",
        state="awaiting_payment",
        country_code="US",
        label="personal",
        checkout_url="https://checkout.test",
    )
    sdk = NS(
        numbers=NS(
            create=AsyncMock(side_effect=conflict),
            list=AsyncMock(
                return_value=NS(items=[pending], pagination=NS(has_next=False))
            ),
        )
    )
    with pytest.raises(CloudConflict) as caught:
        asyncio.run(numbers.Numbers(client=sdk).create(country="US", **options))
    assert not isinstance(caught.value, PurchaseInProgress)


@pytest.mark.parametrize("plan", ["included", "included_only"])
def test_pending_purchase_only_resumes_verified_rental(plan):
    response = httpx.Response(
        409, request=httpx.Request("POST", "https://example.test")
    )
    conflict = APIStatusError(
        "conflict", response=response, body={"code": "purchase_in_progress"}
    )
    pending = NS(
        id="pending",
        state="awaiting_payment",
        country_code="US",
        label="work",
        checkout_url="https://checkout.test",
    )
    endpoint = NS(
        create=AsyncMock(side_effect=conflict),
        list=AsyncMock(return_value=NS(items=[pending], pagination=NS(has_next=False))),
        delete=AsyncMock(),
    )
    with pytest.raises(CloudConflict) as caught:
        asyncio.run(
            numbers.Numbers(client=NS(numbers=endpoint)).create(
                country="US", label="work", billing_preference=plan
            )
        )
    if plan == "included":
        assert isinstance(caught.value, PurchaseInProgress)
        assert caught.value.checkout.resource_id == "pending"
        endpoint.list.assert_awaited_once()
    else:
        assert not isinstance(caught.value, PurchaseInProgress)
        endpoint.list.assert_not_awaited()
    endpoint.create.assert_awaited_once()
    endpoint.delete.assert_not_awaited()


@pytest.mark.parametrize("intermediate", [[], ["provisioning"]])
def test_number_wait_ready_uses_activation_seen_during_checkout_poll(
    monkeypatch, intermediate
):
    retrieve = AsyncMock(
        side_effect=[
            NS(data=NS(state="awaiting_payment", checkout_url=None, phone_number=None)),
            *(
                NS(data=NS(state=state, checkout_url=None, phone_number=None))
                for state in intermediate
            ),
            NS(
                data=NS(
                    state="active",
                    checkout_url=None,
                    phone_number="+123",
                    device_binding=None,
                )
            ),
        ]
    )
    number = CloudPhoneNumber("existing", client=NS(numbers=NS(retrieve=retrieve)))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    assert asyncio.run(number.wait_ready()) is number
    assert number.phone_number == "+123"


def test_awaiting_existing_pending_number_only_reads_once():
    data = NS(
        state="awaiting_payment",
        checkout_url="https://example.test/checkout",
        phone_number=None,
        device_binding=None,
    )
    retrieve = AsyncMock(return_value=NS(data=data))
    number = CloudPhoneNumber("pending", client=NS(numbers=NS(retrieve=retrieve)))

    async def run():
        assert await number is number

    asyncio.run(run())
    retrieve.assert_awaited_once_with("pending")


@pytest.mark.parametrize(
    "plan,country",
    [("included_only", "US"), ("rent", "GB")],
)
def test_incompatible_pending_purchase_does_not_open_checkout(plan, country):
    response = httpx.Response(
        409, request=httpx.Request("POST", "https://example.test")
    )
    conflict = APIStatusError(
        "conflict", response=response, body={"code": "purchase_in_progress"}
    )
    pending = NS(
        id="pending",
        state="awaiting_payment",
        country_code="US",
        label=None,
        checkout_url="https://checkout.test",
    )
    sdk = NS(
        numbers=NS(
            create=AsyncMock(side_effect=conflict),
            list=AsyncMock(
                return_value=NS(items=[pending], pagination=NS(has_next=False))
            ),
        )
    )
    callback = AsyncMock(side_effect=AssertionError("unexpected checkout"))

    async def run():
        with pytest.raises(CloudConflict) as caught:
            await create_number(
                client=sdk,
                country=country,
                billing_preference=plan,
                on_checkout=callback,
            )
        assert (
            not isinstance(caught.value, PurchaseInProgress)
            or caught.value.checkout is None
        )
        callback.assert_not_awaited()

    asyncio.run(run())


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


@pytest.mark.parametrize("states", [["active"], ["provisioning", "active"]])
def test_activation_without_checkout_url(monkeypatch, states):
    retrieve = AsyncMock(side_effect=[PaymentSnapshot(state) for state in states])
    adapter = PaymentFlow("number", "existing", retrieve)
    callback = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    result = asyncio.run(
        adapter.wait_for_payment(
            PaymentSnapshot("awaiting_payment"),
            resume=AsyncMock(),
            on_checkout=callback,
        )
    )
    assert result.status == "active"
    callback.assert_not_awaited()


@pytest.mark.parametrize("resource", [CloudPhoneNumber, CloudMailbox])
def test_create_without_checkout_url_returns_usable_resource(monkeypatch, resource):
    def response(state):
        if resource is CloudPhoneNumber:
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
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    async def run():
        if resource is CloudMailbox:
            from mobilerun.core.mailbox import create_mailbox

            product = await create_mailbox(client=sdk)
            assert product.address == "a@example.test"
            endpoint.delete.assert_not_awaited()
            return
        product = await create_number(client=sdk)
        assert product.phone_number == "+123"
        endpoint.delete.assert_not_awaited()

    asyncio.run(run())
