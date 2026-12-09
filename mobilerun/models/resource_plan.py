"""Allocation preferences for phone numbers and mailboxes."""

from enum import StrEnum
from typing import Literal


class ResourcePlan(StrEnum):
    """Phone number and mailbox allocation preferences."""

    AUTO = "auto"
    INCLUDED = "included"
    RENT = "rent"

    @property
    def sdk_preference(self) -> Literal["included", "included_only", "rent"]:
        """Translate the selected plan to the cloud SDK's allocation preference."""
        if self is ResourcePlan.INCLUDED:
            return "included_only"
        if self is ResourcePlan.RENT:
            return "rent"
        return "included"
