"""Shared explicit commerce option for cloud commands."""

import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from typing import Any, TypeVar, overload

import click

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.config.settings import get_settings
from mobilerun.errors.base import MobilerunError
from mobilerun.errors.cloud import BillingError, BillingRequired
from mobilerun.models.billing import Billing
from mobilerun.utils.terminal import can_prompt

F = TypeVar("F", bound=Callable[..., Any])


class BillingConsentError(MobilerunError):
    """Consent was declined or unavailable, potentially inside an action."""

    value_safe = True


class _BillingChoice(click.Choice):
    def convert(
        self, value: Any, param: click.Parameter | None, ctx: click.Context | None
    ) -> Billing:
        try:
            return BillingPolicy(value).require(Billing.NO_COMMERCE, "Cloud request")
        except BillingError:
            pass
        self.fail(f"Choose one of: {', '.join(self.choices)}.", param, ctx)


async def confirm_paid_action(operation: str, *, yes: bool) -> None:
    """Ask before a paid action, or require explicit consent in automation."""
    if yes:
        return
    if not can_prompt(sys.stderr):
        raise BillingConsentError(
            "Refusing to proceed without confirmation; pass --yes."
        )
    from mobilerun.cli.base import safety

    with redirect_stdout(sys.stderr):
        if not await safety.confirm_prompt_async(
            f"{operation} with paid billing (charges may apply)?", default=False
        ):
            raise BillingConsentError("Cancelled.")


@overload
def billing_option(function: F) -> F: ...


@overload
def billing_option(*, minimum: Billing, operation: str) -> Callable[[F], F]: ...


def billing_option(
    function: F | None = None,
    *,
    minimum: Billing | None = None,
    operation: str = "Cloud request",
) -> F | Callable[[F], F]:
    def preflight(
        ctx: click.Context, param: click.Parameter, value: Billing
    ) -> Billing:
        if ctx.resilient_parsing or minimum is None:
            return value
        try:
            return BillingPolicy(value).require(minimum, operation)
        except BillingRequired as exc:
            raise click.ClickException(str(exc)) from None

    decorate = click.option(
        "--billing",
        type=_BillingChoice([mode.value for mode in Billing]),
        default=lambda: get_settings().MOBILERUN_BILLING.value,
        show_default="MOBILERUN_BILLING",
        callback=preflight if minimum is not None else None,
        help=(
            "Billing mode: no_commerce blocks purchases; included allows included resources; "
            "paid allows paid resources. Default: MOBILERUN_BILLING (paid)."
        ),
    )
    return decorate if function is None else decorate(function)
