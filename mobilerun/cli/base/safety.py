"""Explicit consent before purchases and destructive operations."""

import sys
from contextlib import nullcontext, redirect_stdout

import click

from mobilerun.cli.base import menu
from mobilerun.cli.base.prompts import confirm_prompt_async
from mobilerun.errors.base import MobilerunError
from mobilerun.utils.terminal import can_prompt

SMS_BILLING = "SMS pricing depends on your account; sending may incur charges."
STORAGE_BILLING = "Storage uses included capacity first; permitted overage is billed."


def rental_billing(plan: str | None) -> str:
    """Describe how the selected rental preference handles payment."""
    if plan == "included_only":
        return "It uses only your plan's included allowance; creation fails if none is left."
    if plan == "rent":
        return "This skips the included allowance; a payment link opens to complete the purchase."
    return "It uses your plan's included allowance. If it exceeds the allowance, a payment link opens to complete the purchase."


class ConsentError(MobilerunError):
    """Consent was declined or unavailable, potentially inside an action."""


async def confirm_paid_action(
    operation: str,
    *,
    yes: bool,
    billing: str,
) -> None:
    """Confirm a chargeable action on stderr without touching stdout."""
    if yes:
        return
    if not can_prompt(sys.stderr):
        raise ConsentError("Refusing to proceed without confirmation; pass --yes.")
    with redirect_stdout(sys.stderr):
        if not await confirm_prompt_async(f"{operation}?\n{billing}", default=True):
            raise ConsentError("Cancelled.")


async def confirm_action_async(
    action: str, warning: str, *, yes: bool, err: bool = False
) -> None:
    """Detect the original streams before optionally routing prompts to stderr."""
    interactive = menu.is_interactive()
    with redirect_stdout(sys.stderr) if err else nullcontext():
        if not interactive:
            if not yes:
                raise click.ClickException(
                    f"Refusing to {action} without confirmation; pass --yes."
                )
            return

        click.echo(warning)
        if not yes and not await confirm_prompt_async("Continue?", default=False):
            click.get_current_context().exit(0)
