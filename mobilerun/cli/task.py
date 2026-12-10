"""Run, inspect and stop Mobilerun Cloud tasks."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext, redirect_stdout
from pathlib import Path
from typing import Any

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import MenuGroup, is_interactive
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import confirm_action_async, confirm_paid_action
from mobilerun.cli.devices.base.selection import open_client
from mobilerun.cli.devices.utils.approval import cli_hitl_gate
from mobilerun.cli.devices.utils.connection.device import pick_device
from mobilerun.clients.cloud.resources.tasks import Tasks
from mobilerun.clients.cloud.transport import client as connection
from mobilerun.clients.cloud.transport.presigned_transfer import SignedHTTP
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.errors.cloud import (
    CloudAPIError,
    CloudAuthRequired,
    CloudResourceNotFound,
)
from mobilerun.models.results import ExecutionResult


@click.group(cls=MenuGroup)
def task() -> None:
    """Run, inspect and stop cloud tasks."""


@task.command()
@click.argument("args", nargs=-1, required=True, metavar="[DEVICE] INSTRUCTION")
@click.option("--model", help="Model (default: decided by the API).")
@click.option(
    "--vision/--no-vision", default=None, help="Vision (default: decided by the API)."
)
@click.option(
    "--reasoning/--no-reasoning",
    default=None,
    help="Reasoning (default: decided by the API).",
)
@click.option(
    "--timeout",
    type=int,
    help="Execution timeout in seconds (default: decided by the API).",
)
@click.option(
    "--max-steps", type=int, help="Maximum steps (default: decided by the API)."
)
@click.option("--yes", is_flag=True, help="Approve without prompting.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.option("--base-url", help="Cloud API base URL.")
@coro
async def run(
    args: tuple[str, ...],
    model: str | None,
    vision: bool | None,
    reasoning: bool | None,
    timeout: int | None,
    max_steps: int | None,
    yes: bool,
    as_json: bool,
    base_url: str | None,
) -> None:
    """Run INSTRUCTION on an existing cloud device; charges may apply."""
    if len(args) > 2:
        raise click.UsageError(
            "Pass [DEVICE] INSTRUCTION; quote instructions with spaces."
        )
    device_id = args[0] if len(args) == 2 else None
    instruction = args[-1]
    if device_id is None:
        with redirect_stdout(sys.stderr) if as_json else nullcontext():
            if not is_interactive():
                raise click.UsageError("Pass DEVICE in non-interactive mode.")
    if device_id is not None:
        await confirm_paid_action(
            f"Run cloud task on {device_id}: {instruction}", yes=yes
        )
    async with open_client(
        base_url=base_url, cloud=True, hitl_gate=cli_hitl_gate(yes=yes)
    ) as session:
        if device_id is None:
            with redirect_stdout(sys.stderr) if as_json else nullcontext():
                device_id = (await pick_device(session, "cloud")).device_id
            await confirm_paid_action(
                f"Run cloud task on {device_id}: {instruction}", yes=yes
            )
        device = await session.connect(device_id, backend="cloud")
        operator = CloudAgentOperator(
            base_url=base_url,
            on_task_started=lambda task_id: click.echo(f"Task ID: {task_id}", err=True),
            on_task_warning=lambda message: click.echo(f"Warning: {message}", err=True),
        )
        try:
            result: ExecutionResult[Any] = await operator.do(
                device,
                instruction,
                llm_model=model,
                vision=vision,
                reasoning=reasoning,
                execution_timeout=timeout,
                max_steps=max_steps,
            )
        except asyncio.CancelledError:
            raise click.Abort() from None
    if as_json:
        click.echo(json.dumps(result.model_dump(mode="json", exclude_none=True)))
    else:
        render.kv((("Success", result.success), ("Answer", result.answer or "")))
    if not result.success:
        raise click.exceptions.Exit(1)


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
        result = await Tasks().status(task_id)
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
@click.option(
    "--out",
    type=click.Path(path_type=Path, file_okay=False),
    help="Save screenshots to DIR.",
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def trajectory(task_id: str, out: Path | None, as_json: bool) -> None:
    """Show TASK_ID's trajectory and optionally download screenshots."""
    async with _task_errors(task_id):
        result = await Tasks().trajectory(task_id)
    if out is not None:
        try:
            screenshots = []
            for event in result.trajectory:
                if getattr(event, "event", None) == "ScreenshotEvent":
                    info = event.model_dump(mode="json", warnings=False)["data"]
                    if type(info["index"]) is not int or not isinstance(
                        info["url"], str
                    ):
                        raise ValueError("Invalid screenshot data")
                    screenshots.append((info["index"], info["url"]))
            out.mkdir(parents=True, exist_ok=True)
            for index, url in screenshots:
                content = await SignedHTTP.download(url)
                with (out / f"screenshot-{index}.png").open("xb") as file:
                    file.write(content)
        except Exception:
            raise click.ClickException("Could not save task screenshots.") from None
    data = result.model_dump(mode="json", exclude_none=True)
    click.echo(json.dumps(data, indent=None if as_json else 2))


@task.command()
@click.argument("task_id")
@click.option("--yes", is_flag=True, help="Stop without prompting.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def stop(task_id: str, yes: bool, as_json: bool) -> None:
    """Stop TASK_ID if it is still running."""
    await confirm_action_async(
        "stop the task", "This stops the task.", yes=yes, err=as_json
    )
    async with (
        _task_errors(task_id),
        connection.cloud_client() as client,
    ):
        tasks = Tasks(client=client)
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
