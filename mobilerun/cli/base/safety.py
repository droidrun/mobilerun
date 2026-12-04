"""Explicit consent before purchases and destructive operations."""

import sys
from contextlib import nullcontext, redirect_stdout

import click

from mobilerun.cli.base import menu
from mobilerun.cli.base.prompts import confirm_prompt_async


async def confirm_action_async(
    action: str, billing: str, warning: str, *, yes: bool, err: bool = False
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

        chargeable = action in {"send SMS", "reboot cloud phone"}
        click.echo(
            f"Billing: {billing}. {warning}"
            if chargeable and billing == "paid"
            else warning
        )
        if not yes and not await confirm_prompt_async("Continue?", default=False):
            click.get_current_context().exit(0)
