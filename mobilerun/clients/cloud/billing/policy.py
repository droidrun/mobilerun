"""Commerce authorization for cloud account resources."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from mobilerun.clients.cloud.billing import operations
from mobilerun.config.settings import get_settings
from mobilerun.errors.cloud import BillingError, BillingRequired
from mobilerun.models.billing import Billing, ResourcePlan


def require(
    operation_key: str,
    billing: Billing | str | None,
    plan: ResourcePlan | str | None = None,
) -> Billing:
    """Check the operation's minimum and return the normalized mode."""
    row = operations.OPERATIONS[operation_key]
    minimum = row.minimum
    try:
        if (
            plan is not None
            and ResourcePlan(plan) is ResourcePlan.RENT
            and row.rent_minimum is not None
        ):
            minimum = row.rent_minimum
    except (ValueError, TypeError):
        pass
    else:
        mode = Billing.try_parse(
            get_settings().MOBILERUN_BILLING if billing is None else billing
        )
        if mode is not None:
            if list(Billing).index(mode) < list(Billing).index(minimum):
                raise BillingRequired(needed=minimum, given=mode, operation=row.label)
            return mode
    raise BillingError(
        operation=row.invalid_operation or row.label,
        code="invalid_billing",
        required_billing=minimum.value,
    )


def validate_billing(billing: Billing | str | None) -> Billing:
    """Normalize a billing mode without authorizing any operation."""
    mode = Billing.try_parse(
        get_settings().MOBILERUN_BILLING if billing is None else billing
    )
    if mode is None:
        raise BillingError(
            operation="Cloud request",
            code="invalid_billing",
            required_billing=Billing.NO_COMMERCE.value,
        )
    return mode


def resource_preference(
    mode: Billing, plan: ResourcePlan | str | None = None
) -> Literal["included", "included_only", "rent"]:
    """Translate an authorized number or mailbox plan to the SDK preference."""
    if plan == ResourcePlan.RENT:
        return "rent"
    if plan == ResourcePlan.INCLUDED or mode is Billing.INCLUDED:
        return "included_only"
    return "included"


def validate_create_params(params: Mapping[str, object]) -> None:
    """Prevent extra fields from overriding commerce policy."""

    def forbidden(key: object) -> bool:
        return isinstance(key, str) and key.replace("_", "").lower().startswith(
            ("billing", "proxy", "connect")
        )

    pending = [params.get("extra_body") or {}, params.get("extra_query") or {}]
    while pending:
        value = pending.pop()
        if isinstance(value, Mapping):
            if any(forbidden(key) for key in value):
                raise BillingError(code="billing_override")
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    if any(forbidden(key) for key in params):
        raise BillingError(code="billing_override")
