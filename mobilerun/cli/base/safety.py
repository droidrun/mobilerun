"""Explicit consent before purchases and destructive operations."""

import sys
from contextlib import nullcontext, redirect_stdout

import click

from mobilerun.cli.base import menu
from mobilerun.cli.base.prompts import confirm_prompt_async
from mobilerun.errors.base import MobilerunError
from mobilerun.utils.terminal import can_prompt


class ConsentError(MobilerunError):
    """Consent was declined or unavailable, potentially inside an action."""


async def confirm_paid_action(operation: str, *, yes: bool) -> None:
    """Confirm a chargeable action on stderr without touching stdout."""
    if yes:
        return
    if not can_prompt(sys.stderr):
        raise ConsentError("Refusing to proceed without confirmation; pass --yes.")
    with redirect_stdout(sys.stderr):
        if not await confirm_prompt_async(
            f"{operation} (charges may apply)?", default=False
        ):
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
