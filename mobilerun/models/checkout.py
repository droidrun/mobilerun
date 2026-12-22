"""Public checkout details for a pending cloud resource."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

RentalPlan = Literal["included", "included_only", "rent"]
CheckoutMode = Literal["error", "print", "browser"]


@dataclass(frozen=True)
class Checkout:
    url: str = field(repr=False)
    expires_at: datetime | None
    resource: str
    resource_id: str


CheckoutCallback = Callable[[Checkout], Awaitable[None] | None]


@dataclass(frozen=True)
class PaymentSnapshot:
    status: str
    url: str | None = field(default=None, repr=False)
    expires_at: datetime | None = None
