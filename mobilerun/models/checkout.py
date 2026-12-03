"""Public checkout details for a pending cloud resource."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

AWAITING_PAYMENT = "awaiting_payment"
AWAITING_PAYMENT_STATUSES = frozenset({AWAITING_PAYMENT, "pending_payment"})


@dataclass(frozen=True)
class Checkout:
    url: str
    expires_at: datetime | None
    resource: str
    resource_id: str


CheckoutCallback = Callable[[Checkout], Awaitable[None] | None]


@dataclass(frozen=True)
class PaymentSnapshot:
    status: str
    url: str | None = None
    expires_at: datetime | None = None
