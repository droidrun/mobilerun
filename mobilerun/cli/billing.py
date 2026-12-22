"""List the registered commands that may incur charges."""

import json
from collections.abc import Iterator
from dataclasses import asdict

import click

from mobilerun.cli.base.menu import MenuGroup
from mobilerun.models.billing import Billing


def paid_commands(
    ctx: click.Context, path: str = ""
) -> Iterator[tuple[str, click.Command, Billing]]:
    """Walk lazy and regular Click groups without invoking command callbacks."""
    command = ctx.command
    spec = getattr(command, "billing", None)
    if isinstance(spec, Billing):
        yield path, command, spec
    if isinstance(command, click.Group):
        for name in command.list_commands(ctx):
            child = command.get_command(ctx, name)
            if child is not None:
                with click.Context(child, info_name=name, parent=ctx) as child_ctx:
                    yield from paid_commands(child_ctx, f"{path} {name}".strip())


@click.group(cls=MenuGroup)
def billing() -> None:
    """See which Mobilerun commands can incur charges."""


@billing.command()
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.pass_context
def commands(ctx: click.Context, as_json: bool) -> None:
    """List billable commands, including installed plugins."""
    entries = list(paid_commands(ctx.find_root()))
    if as_json:
        click.echo(
            json.dumps([{"command": path, **asdict(spec)} for path, _, spec in entries])
        )
    else:
        for path, _, spec in entries:
            plans = ", ".join(spec.plans) or "none"
            checkout = "yes" if spec.checkout else "no"
            click.echo(
                f"mobilerun {path} — {spec.charges} (plans: {plans}; checkout: {checkout})"
            )
