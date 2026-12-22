"""Public billing declaration for built-in and plugin Click commands."""

import asyncio
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar

import click

import mobilerun.models.billing as billing_models
from mobilerun.cli.base.safety import confirm_paid_action

C = TypeVar("C", bound=click.Command)


def paid(
    billing: billing_models.Billing,
    *,
    when: Callable[[click.Context], bool] | None = None,
) -> Callable[[C], C]:
    """Declare charges and require consent when the parsed command is billable."""

    def decorate(command: C) -> C:
        callback = command.callback
        if callback is None:
            raise TypeError("@paid requires a Click command with a callback")

        @wraps(callback)
        def invoke(*, yes: bool, **kwargs: Any) -> Any:
            if not yes and (when is None or when(click.get_current_context())):
                asyncio.run(confirm_paid_action(billing.charges))
            return callback(**kwargs)

        command.callback = invoke
        # Device commands already have a generic approval flag. Replace it, not append a second one.
        command.params = [p for p in command.params if p.name != "yes"]
        click.option(
            "--yes", "-y", is_flag=True, help="Confirm charges without prompting."
        )(command)
        click.option("--json", "as_json", is_flag=True, help="Output JSON.")(command)
        if billing.plans:
            click.option(
                "--plan",
                type=click.Choice(billing.plans),
                default=None,
                help="Choose how the resource is billed.",
            )(command)
        if billing.checkout:
            click.option(
                "--payment-timeout",
                type=click.FloatRange(min=0, min_open=True),
                default=600,
                show_default=True,
                help="Payment wait timeout in seconds.",
            )(command)
        command.short_help = command.short_help or command.get_short_help_str()
        help_text = f"May incur charges: {billing.charges}"
        command.help = f"{command.help}\n\n{help_text}" if command.help else help_text
        # click.Command has no typed slot for custom metadata; readers use getattr(cmd, "billing").
        command.billing = billing  # type: ignore[attr-defined]
        return command

    return decorate
