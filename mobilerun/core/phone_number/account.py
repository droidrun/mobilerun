"""Explicit account-level number purchases and management."""

import asyncio
import inspect
from collections.abc import AsyncIterator, Callable
from functools import partial
from typing import Protocol

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources.numbers import NumberCreateOptions, Numbers
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.clients.cloud.transport.errors import account_call as _account_call
from mobilerun.clients.cloud.transport.errors import resource_recovery
from mobilerun.core.phone_number.cloud import CloudPhoneNumber
from mobilerun.errors import PaymentRequired, PurchaseInProgress
from mobilerun.models.checkout import (
    AWAITING_PAYMENT_STATUSES,
    CheckoutCallback,
    PaymentSnapshot,
)
from mobilerun.models.phone_number import NumberProduct
from mobilerun.utils.checkout.presentation import CheckoutMode, checkout_callback


class _Binding(Protocol):
    @property
    def device_id(self) -> str: ...


class _Row(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def phone_number(self) -> str | None: ...
    @property
    def country_code(self) -> str | None: ...
    @property
    def state(self) -> str: ...
    @property
    def label(self) -> str | None: ...
    @property
    def device_binding(self) -> _Binding | None: ...


def _product(row: _Row) -> NumberProduct:
    return NumberProduct(
        row.id,
        row.phone_number,
        row.country_code,
        row.state,
        row.label,
        row.device_binding.device_id if row.device_binding else None,
    )


async def list_numbers(
    *, client: AsyncMobilerun | None = None
) -> AsyncIterator[NumberProduct]:
    """List account numbers across all pages without checkout details."""
    for row in await _account_call(Numbers(client=client).list()):
        yield _product(row)


async def get_number(
    number_id: str, *, client: AsyncMobilerun | None = None
) -> NumberProduct:
    return _product(
        (await _account_call(Numbers(client=client).retrieve(number_id))).data
    )


async def included_available(
    country: str, *, client: AsyncMobilerun | None = None
) -> int:
    data = (
        await _account_call(Numbers(client=client).capacity(country.strip().upper()))
    ).data
    return 0 if data.status == "not_included" else data.remaining


async def release_number(
    number_id: str, *, client: AsyncMobilerun | None = None
) -> str:
    return (await _account_call(Numbers(client=client).delete(number_id))).data.state


async def create_number(
    country: str | None = None,
    *,
    billing_preference: str | None = None,
    label: str | None = None,
    name: str | None = None,
    client: AsyncMobilerun | None = None,
    checkout: CheckoutMode = "error",
    payment_timeout: float = 600,
    on_checkout: CheckoutCallback | None = None,
    _on_created: Callable[[str], None] | None = None,
) -> CloudPhoneNumber:
    """Purchase and load a cloud number; this may incur charges."""
    numbers = Numbers(client=client)
    callback = checkout_callback(checkout, on_checkout)

    async def state(number_id: str) -> PaymentSnapshot:
        data = (await _account_call(numbers.retrieve(number_id))).data
        return PaymentSnapshot(data.state, data.checkout_url)

    async def resume(number_id: str, timeout: float) -> CloudPhoneNumber:
        with resource_recovery("phone number", lambda: number_id):
            number = CloudPhoneNumber(number_id, client=client, name=name)
            return await _account_call(number.wait_until_paid(timeout))

    params: NumberCreateOptions = {}
    if country is not None:
        params["country"] = country.strip().upper()
    if label is not None:
        params["label"] = label
    created_id: str | None = None

    def remember(number_id: str) -> None:
        nonlocal created_id
        created_id = number_id
        if _on_created is not None:
            _on_created(number_id)

    try:
        with resource_recovery("phone number", lambda: created_id):
            result = await _account_call(
                numbers.create(
                    billing_preference=billing_preference,
                    on_checkout=callback,
                    payment_timeout=payment_timeout,
                    _on_created=remember,
                    **params,
                )
            )
    except PurchaseInProgress as exc:
        if not exc.resource_id:
            raise
        if exc.checkout is None:
            number_id = exc.resource_id

            initial = await state(number_id)
            if initial.status not in AWAITING_PAYMENT_STATUSES:
                return await resume(number_id, payment_timeout)
            try:
                await PaymentFlow(
                    "phone number", number_id, partial(state, number_id)
                ).wait_for_payment(
                    initial,
                    resume=partial(resume, number_id),
                    on_checkout=callback,
                    timeout=payment_timeout,
                )
            except PaymentRequired as payment:
                pending_checkout = payment.checkout
            else:
                return await resume(number_id, payment_timeout)
        elif callback is not None:
            async with asyncio.timeout(payment_timeout):
                outcome = callback(exc.checkout)
                if inspect.isawaitable(outcome):
                    await outcome
                return await resume(exc.resource_id, payment_timeout)
        else:
            pending_checkout = exc.checkout
    except PaymentRequired as exc:
        pending_checkout = exc.checkout
    else:
        return await resume(result.data.number_id, payment_timeout)

    async def wait(timeout: float) -> CloudPhoneNumber:
        number_id = pending_checkout.resource_id
        if not number_id:
            raise ValueError("Checkout is missing a number id")
        return await resume(number_id, timeout)

    raise PaymentRequired(pending_checkout, wait) from None
