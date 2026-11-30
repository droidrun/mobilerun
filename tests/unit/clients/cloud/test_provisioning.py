"""Cloud phone billing policy and account resource provisioning."""

import asyncio
import logging
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_core import CloudPlan
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud import numbers
from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.clients.cloud.payments import PaymentFlow
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.errors import (
    BillingError,
    CloudConflict,
    CloudError,
    PurchaseInProgress,
)
from mobilerun.errors.cloud import BillingRequired
from mobilerun.models import Billing
from mobilerun.models.checkout import PaymentSnapshot


def test_bound_phone_adapter_reuses_factory_and_resolves_default_at_creation(
    monkeypatch,
):
    monkeypatch.setenv("MOBILERUN_BILLING", "included")
    assert BillingPolicy.cloud_phone_plan() == "subscription"
    monkeypatch.setenv("MOBILERUN_BILLING", "paid")
    assert BillingPolicy.cloud_phone_plan() == "auto"


@pytest.mark.parametrize(
    "environment,billing,plan,keep,expected",
    [
        (None, None, None, True, "auto"),
        ("included", None, None, True, "subscription"),
        ("no_commerce", "paid", "minute", False, "minute"),
        ("paid", "included", "subscription", True, "subscription"),
        ("paid", None, None, False, "auto"),
    ],
)
def test_create_cloud_phone_applies_billing_before_core(
    monkeypatch: pytest.MonkeyPatch,
    environment: str | None,
    billing: str | None,
    plan: CloudPlan | None,
    keep: bool,
    expected: CloudPlan,
) -> None:
    if environment is None:
        monkeypatch.delenv("MOBILERUN_BILLING", raising=False)
    else:
        monkeypatch.setenv("MOBILERUN_BILLING", environment)
    assert BillingPolicy.cloud_phone_plan(plan, billing=billing) == expected


@pytest.mark.parametrize(
    "environment,billing,plan,required",
    [
        ("no_commerce", None, None, Billing.INCLUDED),
        ("no_commerce", None, "minute", Billing.PAID),
        ("paid", "no_commerce", "subscription", Billing.INCLUDED),
        ("paid", "included", "auto", Billing.PAID),
        ("included", None, "minute", Billing.PAID),
    ],
)
def test_create_cloud_phone_rejects_restricted_billing(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    billing: str | None,
    plan: CloudPlan | None,
    required: Billing,
) -> None:
    monkeypatch.setenv("MOBILERUN_BILLING", environment)
    with pytest.raises(BillingRequired) as caught:
        BillingPolicy.cloud_phone_plan(plan, billing=billing)

    assert caught.value.needed is required


def test_create_cloud_phone_does_not_echo_invalid_plan() -> None:
    with pytest.raises(ValueError, match="plan must be auto, subscription or minute"):
        BillingPolicy.cloud_phone_plan(
            cast(CloudPlan, "invalid-plan-canary"), billing="paid"
        )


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
    number = CloudPhoneNumber("id", billing="no_commerce")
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
            await resource(
                "existing", client=sdk, on_checkout=AsyncMock(side_effect=failure)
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
        asyncio.run(
            numbers.Numbers(client=sdk, billing=Billing.PAID).create(
                country="US", **options
            )
        )
    assert not isinstance(caught.value, PurchaseInProgress)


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
            NS(data=NS(state="active", checkout_url=None, phone_number="+123")),
        ]
    )
    number = CloudPhoneNumber("existing", client=NS(numbers=NS(retrieve=retrieve)))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    assert asyncio.run(number.wait_ready()) is number
    assert number.phone_number == "+123"


@pytest.mark.parametrize(
    "billing,plan,country",
    [("included", "auto", "US"), ("paid", "included", "US"), ("paid", "rent", "GB")],
)
def test_incompatible_pending_purchase_does_not_open_checkout(billing, plan, country):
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
            await CloudPhoneNumber(
                client=sdk,
                country=country,
                billing=billing,
                plan=plan,
                on_checkout=callback,
            )
        assert (
            not isinstance(caught.value, PurchaseInProgress)
            or caught.value.checkout is None
        )
        callback.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("billing", [Billing.NO_COMMERCE, Billing.INCLUDED])
def test_sms_requires_paid_before_transport(billing):
    send = AsyncMock()
    sdk = NS(numbers=NS(messages=NS(send=send)))
    with pytest.raises(BillingError):
        asyncio.run(
            numbers.Numbers(billing=billing, client=sdk).send(
                "existing", "+123", "test"
            )
        )
    send.assert_not_awaited()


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
        async with resource(client=sdk, billing=Billing.PAID) as handle:
            if resource is CloudPhoneNumber:
                assert (await handle.wait_ready()).phone_number == "+123"
            else:
                assert handle.address == "a@example.test"
        endpoint.delete.assert_awaited_once_with(handle.id)

    asyncio.run(run())
