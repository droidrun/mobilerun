"""Commerce authorization for cloud account resources."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import wraps
from inspect import signature
from typing import Literal, ParamSpec, TypeVar

from mobilerun.errors.cloud import BillingError, BillingRequired
from mobilerun.models.billing import Billing, ResourcePlan

P = ParamSpec("P")
R = TypeVar("R")


class BillingPolicy:
    """Authorize commerce before opening an SDK client or issuing a request."""

    def __init__(self, billing: Billing | str) -> None:
        self._billing = billing

    def require(
        self,
        minimum: Billing,
        operation: str,
        *,
        plan: ResourcePlan | str | None = None,
        invalid_operation: str | None = None,
    ) -> Billing:
        """Check the minimum mode and return the normalized mode."""
        try:
            if plan is not None and ResourcePlan(plan) is ResourcePlan.RENT:
                minimum = Billing.PAID
            mode = Billing(self._billing)
        except (ValueError, TypeError) as exc:
            raise BillingError(
                operation=invalid_operation or operation,
                code="invalid_billing",
                required_billing=minimum.value,
                detail=self._billing,
            ) from exc
        if list(Billing).index(mode) < list(Billing).index(minimum):
            raise BillingRequired(needed=minimum, given=mode, operation=operation)
        return mode

    def resource_preference(
        self, plan: ResourcePlan | str | None = None
    ) -> Literal["included", "included_only", "rent"]:
        """Translate a number or mailbox plan to the SDK billing preference."""
        resource_plan = ResourcePlan.AUTO if plan is None else ResourcePlan(plan)
        if resource_plan is ResourcePlan.RENT:
            return "rent"
        if (
            resource_plan is ResourcePlan.INCLUDED
            or Billing(self._billing) is Billing.INCLUDED
        ):
            return "included_only"
        return "included"

    @classmethod
    def guard(
        cls, minimum: Billing, *, operation: str | None = None
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Authorize unbound sandbox entry points before creating their coroutine."""

        def decorate(function: Callable[P, R]) -> Callable[P, R]:
            sig = signature(function)

            @wraps(function)
            def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
                bound = sig.bind(*args, **kwargs)
                bound.arguments["billing"] = cls(bound.arguments["billing"]).require(
                    minimum,
                    operation or function.__name__,
                    invalid_operation=function.__name__,
                )
                return function(*bound.args, **bound.kwargs)

            return guarded

        return decorate

    @staticmethod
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
