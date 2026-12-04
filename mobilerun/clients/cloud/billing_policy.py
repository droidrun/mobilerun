"""Commerce authorization for cloud account resources."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from mobilerun.config.settings import get_settings
from mobilerun.errors.cloud import BillingError, BillingRequired
from mobilerun.models.billing import Billing, ResourcePlan

if TYPE_CHECKING:
    from mobilerun_core import CloudPlan


class BillingPolicy:
    """Authorize commerce before opening an SDK client or issuing a request."""

    def __init__(self, billing: Billing | str | None = None) -> None:
        self._billing = get_settings().MOBILERUN_BILLING if billing is None else billing

    def require_cloud_creation(self, plan: CloudPlan | None = None) -> Billing:
        """Authorize provisioning before calling core; only subscription is included."""
        minimum = Billing.INCLUDED if plan == "subscription" else Billing.PAID
        return self.require(minimum, "Create cloud phone")

    def require_task_run(self) -> Billing:
        """Authorize task submission, which may incur credit overage."""
        return self.require(Billing.PAID, "Run cloud task")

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
        except (ValueError, TypeError):
            pass
        else:
            mode = Billing.try_parse(self._billing)
            if mode is not None:
                if list(Billing).index(mode) < list(Billing).index(minimum):
                    raise BillingRequired(
                        needed=minimum, given=mode, operation=operation
                    )
                return mode
        raise BillingError(
            operation=invalid_operation or operation,
            code="invalid_billing",
            required_billing=minimum.value,
        )

    def resource_preference(
        self, plan: ResourcePlan | str | None = None
    ) -> Literal["included", "included_only", "rent"]:
        """Translate a number or mailbox plan to the SDK billing preference."""
        mode = self.require(Billing.NO_COMMERCE, "Cloud request", plan=plan)
        resource_plan = ResourcePlan.AUTO if plan is None else ResourcePlan(plan)
        if resource_plan is ResourcePlan.RENT:
            return "rent"
        if resource_plan is ResourcePlan.INCLUDED or mode is Billing.INCLUDED:
            return "included_only"
        return "included"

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
