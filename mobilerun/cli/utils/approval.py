"""CLI consent for device changes that do not incur charges."""

import sys
from contextlib import redirect_stdout

import click

from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import confirm_prompt_async
from mobilerun.errors.consent import ConsentError


async def confirm_device_action(action: str, *, warning: str = "") -> None:
    """Ask before the CLI calls a device mutation, defaulting to no."""
    if click.get_current_context().params.get("yes", False):
        return
    if not is_interactive():
        raise ConsentError(f"Refusing to {action} without confirmation; pass --yes.")
    with redirect_stdout(sys.stderr):
        prompt = f"Approve {action}{warning}?"
        if not await confirm_prompt_async(prompt, default=False):
            raise ConsentError(f"{action} not approved.")
