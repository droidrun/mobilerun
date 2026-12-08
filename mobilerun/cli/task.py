"""Inspect and stop existing Mobilerun Cloud tasks."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import MenuGroup
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import confirm_action_async
from mobilerun.clients.cloud.resources.tasks import Tasks
from mobilerun.clients.cloud.transport import client as connection
from mobilerun.errors.cloud import (
    CloudAPIError,
    CloudAuthRequired,
    CloudResourceNotFound,
)
from mobilerun.models.billing import Billing


@click.group(cls=MenuGroup)
def task() -> None:
    """Inspect and stop cloud tasks."""


@asynccontextmanager
async def _task_errors(task_id: str) -> AsyncIterator[None]:
    try:
        yield
    except CloudResourceNotFound:
        raise click.ClickException(f"Task not found: {task_id}") from None
    except CloudAuthRequired:
        raise click.ClickException(
            "Not logged in (run `mobilerun account login`)."
        ) from None
    except CloudAPIError as exc:
        # Transport errors are sanitized; do not show their raw SDK causes.
        raise click.ClickException(str(exc)) from None


@task.command()
@click.argument("task_id")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def status(task_id: str, as_json: bool) -> None:
    """Show the current state and available results for TASK_ID."""
    async with _task_errors(task_id):
        result = await Tasks(billing=Billing.NO_COMMERCE).status(task_id)
    data = result.model_dump(mode="json", exclude_none=True)
    if as_json:
        click.echo(json.dumps(data))
    else:
        render.kv(
            (
                key.replace("_", " ").capitalize(),
                (
                    render.status(value)
                    if key in ("status", "state")
                    else render.relative_time(value) if key.endswith("_at") else value
                ),
            )
            for key, value in data.items()
        )


@task.command()
@click.argument("task_id")
@click.option("--yes", is_flag=True, help="Stop without prompting.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def stop(task_id: str, yes: bool, as_json: bool) -> None:
    """Stop TASK_ID if it is still running."""
    await confirm_action_async(
        "stop the task", "no commerce", "This stops the task.", yes=yes, err=as_json
    )
    async with (
        _task_errors(task_id),
        connection.cloud_client(billing=Billing.NO_COMMERCE) as client,
    ):
        tasks = Tasks(client=client, billing=Billing.NO_COMMERCE)
        state = await tasks.status(task_id)
        if state.status in {"completed", "failed", "cancelled"}:
            if as_json:
                click.echo(json.dumps({"task_id": task_id, "status": state.status}))
            else:
                click.echo(f"Task {task_id} is already finished ({state.status}).")
            return
        result = await tasks.stop(task_id)
    if not result.cancelled:
        raise click.ClickException(f"Task {task_id} was not stopped; check its status.")
    if as_json:
        click.echo(json.dumps({"task_id": task_id, "cancelled": True}))
    else:
        render.success(f"Stop requested for task {task_id}")
