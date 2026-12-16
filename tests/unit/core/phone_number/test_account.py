import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.errors import PaymentRequired, PurchaseInProgress
from mobilerun.errors.cloud import CloudAPIError
from mobilerun.models.checkout import Checkout


def test_number_requires_existing_identifier():
    with pytest.raises((TypeError, ValueError)):
        CloudPhoneNumber()
    with pytest.raises(ValueError):
        CloudPhoneNumber("")


def test_account_list_returns_safe_products(monkeypatch):
    from mobilerun.core.phone_number import account

    row = NS(
        id="n1",
        phone_number="+123",
        country_code="US",
        state="active",
        label="main",
        device_binding=None,
        checkout_url="secret",
    )
    monkeypatch.setattr(account.Numbers, "list", AsyncMock(return_value=[row]))

    async def collect():
        return [item async for item in account.list_numbers()]

    products = asyncio.run(collect())
    assert products[0].id == "n1"
    assert "secret" not in repr(products[0])
    assert not hasattr(products[0], "checkout_url")


def test_purchase_and_release_are_explicit(monkeypatch):
    from mobilerun.core.phone_number import account

    row = NS(
        id="n1",
        phone_number="+123",
        country_code="US",
        state="active",
        label=None,
        device_binding=None,
        checkout_url=None,
    )
    create = AsyncMock(return_value=NS(data=NS(number_id="n1")))
    delete = AsyncMock(return_value=NS(data=NS(state="cancel_scheduled")))
    monkeypatch.setattr(account.Numbers, "create", create)
    monkeypatch.setattr(
        account.Numbers, "retrieve", AsyncMock(return_value=NS(data=row))
    )
    monkeypatch.setattr(account.Numbers, "delete", delete)
    product = asyncio.run(account.create_number(" us "))
    assert isinstance(product, CloudPhoneNumber)
    assert product.phone_number == "+123"
    assert product.id == "n1"
    assert create.await_args.kwargs["country"] == "US"
    assert asyncio.run(account.release_number(product.id)) == "cancel_scheduled"
    delete.assert_awaited_once_with("n1")


def test_purchase_preserves_id_when_details_fail(monkeypatch):
    from mobilerun.core.phone_number import account

    async def create(self, **kwargs):
        kwargs["_on_created"]("n1")
        return NS(data=NS(number_id="n1", state="provisioning"))

    monkeypatch.setattr(account.Numbers, "create", create)
    monkeypatch.setattr(
        account.Numbers, "retrieve", AsyncMock(side_effect=CloudAPIError(status=503))
    )
    created = []
    with pytest.raises(CloudAPIError) as caught:
        asyncio.run(account.create_number("US", _on_created=created.append))
    assert caught.value.resource_id == "n1"
    assert created == ["n1"]


def test_payment_required_resume_returns_product(monkeypatch):
    from mobilerun.core.phone_number import account

    checkout = Checkout("https://example.test/secret", None, "phone number", "n1")

    async def unused(timeout):
        raise AssertionError("adapter resume is not the public product")

    monkeypatch.setattr(
        account.Numbers,
        "create",
        AsyncMock(side_effect=PaymentRequired(checkout, unused)),
    )
    row = NS(
        id="n1",
        phone_number="+123",
        country_code="US",
        state="active",
        label=None,
        device_binding=None,
        checkout_url=None,
    )
    monkeypatch.setattr(
        account.Numbers, "retrieve", AsyncMock(return_value=NS(data=row))
    )

    async def exercise():
        with pytest.raises(PaymentRequired) as caught:
            await account.create_number()
        product = await caught.value.wait_until_paid(timeout=1)
        assert isinstance(product, CloudPhoneNumber)
        assert product.phone_number == "+123"
        assert await product is product
        assert product.id == "n1"

    asyncio.run(exercise())


def test_account_error_does_not_expose_sdk_cause(monkeypatch):
    from mobilerun.core.phone_number import account

    async def fail(*args, **kwargs):
        try:
            raise RuntimeError("secret sdk body")
        except RuntimeError as exc:
            raise CloudAPIError(operation="Delete number", status=500) from exc

    monkeypatch.setattr(account.Numbers, "delete", fail)
    with pytest.raises(CloudAPIError) as caught:
        asyncio.run(account.release_number("n1"))
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert "secret sdk body" not in str(caught.value)


def test_pending_purchase_checkout_callback_resumes_without_buying_again(monkeypatch):
    from mobilerun.core.phone_number import account

    checkout = Checkout("https://example.test/secret", None, "phone number", "n1")
    create = AsyncMock(side_effect=PurchaseInProgress("n1", checkout))
    monkeypatch.setattr(account.Numbers, "create", create)
    row = NS(
        id="n1",
        phone_number="+123",
        country_code="US",
        state="active",
        label=None,
        device_binding=None,
        checkout_url=None,
    )
    monkeypatch.setattr(
        account.Numbers, "retrieve", AsyncMock(return_value=NS(data=row))
    )
    received = []
    result = asyncio.run(account.create_number(on_checkout=received.append))
    assert result.id == "n1"
    assert received == [checkout]
    assert create.await_count == 1


def test_pending_purchase_without_callback_is_resumable(monkeypatch):
    from mobilerun.core.phone_number import account

    checkout = Checkout("https://example.test/secret", None, "phone number", "n1")
    create = AsyncMock(side_effect=PurchaseInProgress("n1", checkout))
    monkeypatch.setattr(account.Numbers, "create", create)
    row = NS(
        id="n1",
        phone_number="+123",
        country_code="US",
        state="active",
        label=None,
        device_binding=None,
        checkout_url=None,
    )
    monkeypatch.setattr(
        account.Numbers, "retrieve", AsyncMock(return_value=NS(data=row))
    )

    async def exercise():
        with pytest.raises(PaymentRequired) as caught:
            await account.create_number()
        assert caught.value.checkout == checkout
        assert (await caught.value.wait_until_paid(timeout=1)).id == "n1"

    asyncio.run(exercise())
    assert create.await_count == 1


def test_pending_purchase_without_checkout_fetches_checkout(monkeypatch):
    from mobilerun.core.phone_number import account

    monkeypatch.setattr(
        account.Numbers, "create", AsyncMock(side_effect=PurchaseInProgress("n1", None))
    )
    monkeypatch.setattr(
        account.Numbers,
        "retrieve",
        AsyncMock(
            return_value=NS(
                data=NS(
                    state="awaiting_payment", checkout_url="https://example.test/pay"
                )
            )
        ),
    )
    with pytest.raises(PaymentRequired) as caught:
        asyncio.run(account.create_number())
    assert caught.value.checkout.resource_id == "n1"
    assert caught.value.checkout.url == "https://example.test/pay"
