"""Core mutation approval for interactive and automated CLI commands."""

from collections.abc import Awaitable, Callable
from typing import Any

from mobilerun_core import HitlDenied

from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import confirm_prompt_async

AsyncHitlGate = Callable[[str, dict[str, Any]], Awaitable[bool]]


def cli_hitl_gate(*, yes: bool = False) -> AsyncHitlGate:
    """Ask before core mutations without printing arbitrary request arguments."""

    async def approve(action: str, args: dict[str, Any]) -> bool:
        if yes:
            return True
        label = action.replace(".", " ").replace("_", " ")
        if not is_interactive():
            raise HitlDenied(
                action, f"{label} requires interactive approval; pass --yes"
            )
        warning = (
            " (charges may apply)"
            if action == "device.create_cloud" or args.get("may_be_charged") is True
            else ""
        )
        if action == "device.uninstall_app":
            warning = " (app data will be deleted)"
        if not await confirm_prompt_async(f"Approve {label}{warning}?", default=False):
            raise HitlDenied(action, "not approved")
        return True

    return approve
