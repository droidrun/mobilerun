"""List recent sandbox executions."""

import json
from datetime import datetime
from typing import Any

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.run import coro

from ..billing import resolve_billing
from .helpers.deployment_argument import DeploymentArgument
from .helpers.options import billing_option, json_option


def _run_summary(record: dict[str, Any]) -> dict[str, Any]:
    summary = {
        key: record[key]
        for key in ("id", "status", "startedAt", "finishedAt", "invocationId", "flowId")
        if key in record and (record[key] is None or isinstance(record[key], str))
    }
    start, end = summary.get("startedAt"), summary.get("finishedAt")
    if start and end:
        try:
            summary["duration"] = (
                datetime.fromisoformat(end) - datetime.fromisoformat(start)
            ).total_seconds()
        except (ValueError, TypeError):
            pass
    return summary


@click.command("runs")
@click.argument("name", cls=DeploymentArgument)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=10,
    show_default=True,
    help="Maximum runs.",
)
@billing_option
@json_option
@coro
async def runs_command(
    name: str, limit: int, billing: str | None, as_json: bool
) -> None:
    """List recent runs of a sandbox function."""
    from mobilerun.sandbox.execution import recent_runs

    records = await recent_runs(name, limit, billing=resolve_billing(billing))
    if as_json:
        click.echo(json.dumps([_run_summary(record) for record in records]))
    elif not records:
        render.empty("sandbox runs")
    else:
        render.heading(len(records), "sandbox run")
        render.table(
            (
                item["id"],
                render.status(item.get("status")),
                render.relative_time(item.get("startedAt")),
            )
            for item in records
        )
