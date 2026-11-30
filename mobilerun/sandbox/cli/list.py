"""List deployed sandbox functions."""

import json

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.run import coro

from ..billing import resolve_billing
from .helpers.options import billing_option, json_option


@click.command("list")
@billing_option
@json_option
@coro
async def list_command(billing: str | None, as_json: bool) -> None:
    """List deployed sandbox functions."""
    from mobilerun.sandbox.flows import list_deployments

    records = await list_deployments(billing=resolve_billing(billing))
    if as_json:
        click.echo(json.dumps(records))
    elif not records:
        render.empty(
            "sandbox functions", "Run `mobilerun sandbox deploy FILE` to deploy one."
        )
    else:
        render.heading(len(records), "sandbox function")
        render.table(
            (
                item.get("name"),
                item["id"],
                latest.get("version"),
                render.status(latest.get("status")),
            )
            for item in records
            for latest in [item.get("latestVersion", {})]
        )
