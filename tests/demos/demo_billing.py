"""Billing and phone-plan options for executable demos."""

import argparse

from mobilerun_core import CloudPlan

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.errors import BillingError
from mobilerun.models import Billing

BILLING_HELP = "included = included quota only, never charges; paid = included first, then charges (default: configured billing)."
PLAN_HELP = "auto = subscription slot first, then per-minute; minute = always per-minute; subscription = included slot only."


def add_billing(parser: argparse.ArgumentParser, *, plan: bool = False) -> None:
    def parse(value: str) -> Billing:
        try:
            return billing_value(value)
        except BillingError:
            pass
        raise argparse.ArgumentTypeError(f"Choose one of: {', '.join(Billing)}.")

    parser.add_argument(
        "--billing", type=parse, choices=list(Billing), default=None, help=BILLING_HELP
    )
    if plan:
        parser.add_argument(
            "--plan",
            choices=("auto", "minute", "subscription"),
            default=None,
            help=PLAN_HELP,
        )


def billing_value(value: str | None) -> Billing:
    return BillingPolicy(value).require(Billing.NO_COMMERCE, "Cloud request")


def temporary_phone_plan(billing: Billing, plan: str | None) -> CloudPlan:
    """Resolve a core phone plan that cannot overrun billing or skip cleanup."""
    if plan not in (None, "minute"):
        raise ValueError("A temporary cloud phone requires --plan minute.")
    BillingPolicy(billing).require(Billing.PAID, "Create cloud phone")
    return "minute"


def confirmation(billing: Billing) -> str:
    if billing == Billing.INCLUDED:
        return "This uses included quota only (no charges); fails if none is left. Continue? [y/N] "
    if billing == Billing.NO_COMMERCE:
        return (
            "Configured billing no_commerce blocks resource creation. Continue? [y/N] "
        )
    return "This may use paid cloud services. Continue? [y/N] "
