"""Validate allocation preferences for resource requests."""

from collections.abc import Mapping
from typing import Literal

from mobilerun.errors.base import InvalidParameter
from mobilerun.models.resource_plan import ResourcePlan
from mobilerun.utils.validation.resources import validate_literal


def allocation_preference(
    plan: ResourcePlan | str | None, params: Mapping[str, object]
) -> Literal["included", "included_only", "rent"]:
    if plan is not None:
        validate_literal(plan, "plan", tuple(p.value for p in ResourcePlan))
    for key in ("extra_body", "extra_query"):
        value = params.get(key)
        if (
            isinstance(value, Mapping)
            and {"billing_preference", "billingPreference"} & value.keys()
        ):
            raise InvalidParameter(
                "billing_preference", "use plan to select an allocation preference"
            )
    return (ResourcePlan.AUTO if plan is None else ResourcePlan(plan)).sdk_preference
