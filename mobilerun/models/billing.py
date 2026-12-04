"""Billing modes shared by configuration and core resources."""

from enum import StrEnum
from typing import Self


class Billing(StrEnum):
    """NO_COMMERCE blocks creation; INCLUDED uses included quota; PAID permits charges."""

    NO_COMMERCE = "no_commerce"
    INCLUDED = "included"
    PAID = "paid"

    @classmethod
    def try_parse(cls, value: object) -> Self | None:
        """Normalize a mode without propagating errors that echo the input."""
        if not isinstance(value, str):
            return None
        try:
            return cls(value)
        except ValueError:
            return None


class ResourcePlan(StrEnum):
    """Phone number and mailbox allocation preferences."""

    AUTO = "auto"
    INCLUDED = "included"
    RENT = "rent"
