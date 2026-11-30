"""Enable and disable owned sandbox flows."""

import json

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import invoke_with_billing
from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import confirm_action_async
from mobilerun.errors.cloud import BillingRequired
from mobilerun.models.billing import Billing

from ..billing import resolve_billing
from ..errors import TargetedBillingRequired
from .helpers.deployment_argument import DeploymentArgument
from .helpers.options import billing_option, json_option, yes_option


async def _set_enabled(
    names: tuple[str, ...], enabled: bool, billing: str | None, yes: bool, as_json: bool
) -> None:
    from mobilerun.sandbox.billing import require_paid
    from mobilerun.sandbox.flows import set_enabled

    mode = resolve_billing(billing)
    verb = "Enable" if enabled else "Disable"
    names = tuple(dict.fromkeys(names))
    targets = ", ".join(map(repr, names))
    warning = f"{verb} {targets}. Billing: {mode}."
    if enabled:
        summary = f"Enable sandbox flows {targets}"

        async def authorize(attempt: Billing) -> None:
            try:
                require_paid(billing=attempt)
            except BillingRequired as exc:
                raise TargetedBillingRequired(exc, summary) from exc

        _, mode = await invoke_with_billing(
            authorize, mode, yes=yes, confirm_paid=summary
        )
    else:
        try:
            await confirm_action_async(
                "disable sandbox flows", mode, warning, yes=yes, err=True
            )
        except click.exceptions.Exit as exc:
            if as_json and exc.exit_code == 0:
                click.echo("[]")
            raise

    results = []
    for name in names:
        try:
            await set_enabled(name, enabled, billing=mode)
        except (BillingRequired, click.Abort, click.exceptions.Exit):
            raise
        except Exception as exc:
            status = "failed"
            render.error(f"{name!r}: {safe_error_message(exc)}")
        else:
            status = "enabled" if enabled else "disabled"
            if not as_json:
                render.success(f"{name!r}: {status}")
        results.append({"name": name, "status": status})
    if as_json:
        click.echo(json.dumps(results))
    if any(item["status"] == "failed" for item in results):
        click.get_current_context().exit(1)


@click.command("enable")
@click.argument(
    "name",
    cls=DeploymentArgument,
    nargs=-1,
    required=True,
    metavar="NAME...",
    requires_consent=True,
)
@billing_option
@yes_option
@json_option
@coro
async def enable_command(
    name: tuple[str, ...], billing: str | None, yes: bool, as_json: bool
) -> None:
    """Enable one or more owned sandbox flows."""
    await _set_enabled(name, True, billing, yes, as_json)


@click.command("disable")
@click.argument(
    "name", cls=DeploymentArgument, nargs=-1, required=True, metavar="NAME..."
)
@billing_option
@yes_option
@json_option
@coro
async def disable_command(
    name: tuple[str, ...], billing: str | None, yes: bool, as_json: bool
) -> None:
    """Disable one or more owned sandbox flows."""
    await _set_enabled(name, False, billing, yes, as_json)
