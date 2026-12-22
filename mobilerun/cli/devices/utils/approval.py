"""Confirmation for interactive and automated CLI commands."""

from collections.abc import Awaitable, Callable
from typing import Any

import click

from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import confirm_prompt_async

Approve = Callable[[str, dict[str, Any]], Awaitable[None]]


def cli_approval(*, yes: bool = False) -> Approve:
    """Ask before changing a device without printing arbitrary request arguments."""

    async def approve(action: str, args: dict[str, Any]) -> None:
        if yes:
            return
        label = action.replace(".", " ").replace("_", " ")
        if not is_interactive():
            raise click.ClickException(
                f"{label} requires interactive approval; pass --yes"
            )
        may_be_charged = action == "device.create_cloud" or (
            action == "device.resume" and args.get("may_be_charged") is True
        )
        billing = (
            "\nPhone time uses included credits first, then prepaid credits and permitted paid overage."
            if may_be_charged
            else ""
        )
        warning = (
            " (app data will be deleted)" if action == "device.uninstall_app" else ""
        )
        if not await confirm_prompt_async(
            f"Approve {label}{warning}?{billing}",
            default=bool(billing)
            and action in {"device.create_cloud", "device.resume"},
        ):
            raise click.ClickException("not approved")

    return approve
