"""Shared explicit commerce option for cloud commands."""

import sys
from collections.abc import Awaitable, Callable
from contextlib import redirect_stdout
from typing import Any, TypeVar, overload

import click

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.config.settings import get_settings
from mobilerun.errors.base import MobilerunError
from mobilerun.errors.cloud import BillingRequired
from mobilerun.models.billing import Billing
from mobilerun.utils.billing.retry import with_billing_retry
from mobilerun.utils.terminal import can_prompt

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")


class BillingConsentError(MobilerunError):
    """Consent was declined or unavailable, potentially inside an action."""

    value_safe = True


async def invoke_with_billing(
    operation: Callable[[Billing], Awaitable[T]],
    billing: Billing,
    *,
    yes: bool,
    confirm_paid: str | None = None,
) -> tuple[T, Billing]:
    """Confirm opt-in paid operations up front or once at their retry guard."""
    if confirm_paid is not None and billing is Billing.PAID:
        await confirm_paid_action(confirm_paid, yes=yes)

    async def prompt(error: BillingRequired) -> bool:
        return await _confirm(error.confirmation)

    return await with_billing_retry(
        operation,
        billing,
        yes=yes,
        prompt=prompt,
    )


def require_consent_possible(*, yes: bool) -> None:
    """Refuse early when consent was not given and no terminal can ask for it."""
    if not yes and not can_prompt(sys.stderr):
        raise BillingConsentError(
            "Refusing to proceed without confirmation; pass --yes."
        )


async def confirm_paid_action(operation: str, *, yes: bool) -> None:
    """Ask before a paid action, or require explicit consent in automation."""
    require_consent_possible(yes=yes)
    if not yes:
        await _confirm(f"{operation} with paid billing (charges may apply)?")


async def _confirm(message: str) -> bool:
    from mobilerun.cli.base import safety

    with redirect_stdout(sys.stderr):
        if not await safety.confirm_prompt_async(message, default=False):
            raise BillingConsentError("Cancelled.")
    return True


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
    def preflight(ctx: click.Context, param: click.Parameter, value: str) -> Billing:
        if ctx.resilient_parsing or minimum is None:
            return Billing(value)
        try:
            return BillingPolicy(value).require(minimum, operation)
        except BillingRequired as exc:
            raise click.ClickException(str(exc)) from None

    decorate = click.option(
        "--billing",
        type=click.Choice([mode.value for mode in Billing]),
        default=lambda: get_settings().MOBILERUN_BILLING.value,
        show_default="MOBILERUN_BILLING",
        callback=preflight if minimum is not None else None,
        help=(
            "Billing mode: no_commerce blocks purchases; included allows included resources; "
            "paid allows paid resources. Default: MOBILERUN_BILLING (paid)."
        ),
    )
    return decorate if function is None else decorate(function)


def creation_warning(billing: str) -> str:
    if billing == "included":
        return "Uses included quota only (no charges); fails if none is left."
    return "This may incur charges."
