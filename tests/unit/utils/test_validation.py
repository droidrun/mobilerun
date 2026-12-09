"""Shared resource validation remains independent of cloud clients."""

import pytest

from mobilerun.errors.base import InvalidParameter
from mobilerun.models.resource_plan import ResourcePlan
from mobilerun.utils.validation import (
    allocation_preference,
    validate_id,
    validate_literal,
    validate_positive_int,
    validate_timeout,
)


@pytest.mark.parametrize(
    "validator,args",
    [
        (validate_id, (" ", "id")),
        (validate_literal, ("other", "type", ("valid",))),
        (validate_positive_int, (True, "count")),
        (validate_timeout, (float("inf"),)),
        (allocation_preference, (None, {"extra_body": {"billingPreference": "rent"}})),
    ],
)
def test_invalid_values_rejected(validator, args):
    with pytest.raises(InvalidParameter):
        validator(*args)


def test_allocation_preference_uses_resource_plan():
    assert (
        allocation_preference(ResourcePlan.AUTO, {}) == ResourcePlan.AUTO.sdk_preference
    )
