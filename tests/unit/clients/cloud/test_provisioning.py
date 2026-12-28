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
from mobilerun.core.phone_number import telephony
from mobilerun.errors import (
    CloudConflict,
    CloudError,
    PurchaseInProgress,
)
from mobilerun.models.checkout import PaymentSnapshot
from mobilerun.models.tool_call import ToolCallInfo
from mobilerun.utils.tools.dispatch import tool_dispatch_guard
from tests.support.cloud import REQUEST_DEFAULTS


@pytest.mark.parametrize("guard", ["deny", "allow", None])
def test_direct_sms_send_honors_tool_dispatch_guard(guard):
    send = AsyncMock()
    sdk = NS(numbers=NS(messages=NS(send=send)))
    seen = []

    def authorize(info):
        seen.append(info)
        if guard == "deny":
            raise PermissionError("SMS disabled")

    with tool_dispatch_guard(authorize) if guard else nullcontext():
        if guard == "deny":
            with pytest.raises(PermissionError, match="SMS disabled"):
                asyncio.run(telephony.send("existing", "+123", "test", client=sdk))
            send.assert_not_awaited()
        else:
            asyncio.run(telephony.send("existing", "+123", "test", client=sdk))
            send.assert_awaited_once_with("existing", to="+123", body="test")
    assert seen == (
        [ToolCallInfo("extensions.phone_number_send", "extensions.phone_number_send")]
        if guard
        else []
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
    monkeypatch.setattr(
        "mobilerun.core.phone_number.telephony.asyncio.sleep", AsyncMock()
    )
    with caplog.at_level("DEBUG", logger="mobilerun.core.phone_number.telephony"):
        number = asyncio.run(telephony.wait_ready("id")).data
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
        asyncio.run(
            telephony.wait_ready(
                "id",
            )
        )
    assert caught.value.status == state


@pytest.mark.parametrize("timeout", [0, -1])
def test_number_wait_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="positive"):
        asyncio.run(telephony.wait_ready("id", timeout=timeout))


def test_number_wait_explicit_timeout_overrides_setting(monkeypatch):
    monkeypatch.setenv("MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS", "600")
    monkeypatch.setattr(
        numbers.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="provisioning", checkout_url=None))),
    )
    with pytest.raises(TimeoutError, match="0.001s.*provisioning"):
        asyncio.run(telephony.wait_ready("id", timeout=0.001))


def test_number_wait_timeout_reports_last_state(monkeypatch):
    monkeypatch.setenv("MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS", "0.001")
    monkeypatch.setattr(
        numbers.Numbers,
        "retrieve",
        AsyncMock(return_value=NS(data=NS(state="provisioning", checkout_url=None))),
    )
    with pytest.raises(TimeoutError, match="provisioning"):
        asyncio.run(
            telephony.wait_ready(
                "id",
            )
        )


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


def test_number_wait_ready_never_handles_payment(monkeypatch):
    retrieve = AsyncMock(
        return_value=NS(
            data=NS(
                state="awaiting_payment",
                checkout_url="https://checkout.test",
                phone_number=None,
            )
        )
    )
    client = NS(numbers=NS(retrieve=retrieve))
    with pytest.raises(CloudError) as caught:
        asyncio.run(telephony.wait_ready("existing", client=client))
    assert caught.value.status == "awaiting_payment"
    assert "checkout.test" not in str(caught.value)
    retrieve.assert_awaited_once_with("existing", **REQUEST_DEFAULTS)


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
            await numbers.Numbers(client=sdk).create(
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
