"""Allocation preferences retain their API meaning without a client billing mode."""

import pytest

from mobilerun.models import ResourcePlan


@pytest.mark.parametrize(
    "plan,preference",
    [("auto", "included"), ("included", "included_only"), ("rent", "rent")],
)
def test_resource_plan_maps_to_sdk_preference(plan, preference):
    assert ResourcePlan(plan).sdk_preference == preference
