"""Ensure the framework SDK boundary does not retry with higher billing."""

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.clients.cloud.mailboxes import Mailboxes
from mobilerun.clients.cloud.numbers import Numbers
from mobilerun.clients.cloud.proxies import Proxies
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.errors import BillingError, BillingRequired
from mobilerun.errors.base import is_value_safe
from mobilerun.models.billing import Billing


@pytest.mark.parametrize("plan", [None, "auto", "minute", "subscription"])
@pytest.mark.parametrize("default", list(Billing))
def test_cloud_phone_creation_billing_minimum(monkeypatch, default, plan):
    monkeypatch.setenv("MOBILERUN_BILLING", default.value)
    allowed = default is Billing.PAID or (
        default is Billing.INCLUDED and plan == "subscription"
    )
    if allowed:
        assert BillingPolicy().require_cloud_creation(plan) is default
    else:
        with pytest.raises(BillingRequired):
            BillingPolicy().require_cloud_creation(plan)
    assert BillingPolicy("paid").require_cloud_creation(plan) is Billing.PAID


@pytest.mark.parametrize("operation", ["proxy", "number", "mailbox", "sms", "core_sms"])
@pytest.mark.parametrize(
    "default,explicit,allowed",
    [
        ("paid", None, True),
        ("no_commerce", None, False),
        ("no_commerce", Billing.PAID, True),
        ("paid", Billing.NO_COMMERCE, False),
    ],
)
def test_purchase_respects_default_and_explicit_mode(
    monkeypatch, operation, default, explicit, allowed
):
    monkeypatch.setenv("MOBILERUN_BILLING", default)
    response = NS(
        id="proxy",
        status="active",
        payment_url=None,
        data=NS(
            number_id="number",
            id="mailbox",
            state="active",
            status="active",
            checkout_url=None,
        ),
    )
    purchase = AsyncMock(return_value=response)
    sdk = NS(
        connect=NS(proxies=NS(buy=purchase)),
        numbers=NS(create=purchase, messages=NS(send=purchase)),
        mailboxes=NS(create=purchase),
    )
    kwargs = {} if explicit is None else {"billing": explicit}
    if operation == "proxy":
        call = Proxies(client=sdk).buy("US", **kwargs)
    elif operation == "number":
        call = Numbers(client=sdk).create(country="US", **kwargs)
    elif operation == "mailbox":
        call = Mailboxes(client=sdk).create(**kwargs)
    elif operation == "sms":
        call = Numbers(client=sdk).send("number", "5550100", "hello", **kwargs)
    else:
        call = CloudPhoneNumber("number", client=sdk).send("5550100", "hello", **kwargs)
    if allowed:
        assert asyncio.run(call) is response
        purchase.assert_awaited_once()
    else:
        with pytest.raises(BillingRequired, match="Pass --billing") as caught:
            asyncio.run(call)
        assert caught.value.given is Billing.NO_COMMERCE
        assert is_value_safe(caught.value)
        purchase.assert_not_awaited()


def test_guard_error_never_renders_unknown_operation_text():
    error = BillingRequired(
        needed=Billing.PAID, given=Billing.INCLUDED, operation="private value"
    )
    assert "private value" not in str(error)
    assert "private value" not in repr(error)
    assert is_value_safe(error)


@pytest.mark.parametrize("plan", ["auto", "included", None])
def test_included_policy_allows_non_rental_plans(plan):
    assert (
        BillingPolicy(Billing.INCLUDED).require(
            Billing.INCLUDED, "Create number", plan=plan
        )
        is Billing.INCLUDED
    )


def test_included_policy_rejects_rental():
    with pytest.raises(BillingRequired) as raised:
        BillingPolicy(Billing.INCLUDED).require(
            Billing.INCLUDED, "Create number", plan="rent"
        )
    assert raised.value.needed is Billing.PAID
    assert raised.value.given is Billing.INCLUDED


def test_invalid_plan_is_a_billing_error():
    with pytest.raises(BillingError) as raised:
        BillingPolicy(Billing.PAID).require(
            Billing.INCLUDED, "Create number", plan="weekly"
        )
    assert raised.value.code == "invalid_billing"
    assert not isinstance(raised.value, BillingRequired)
