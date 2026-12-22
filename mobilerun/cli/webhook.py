"""Manage webhook endpoints."""

import json
from http import HTTPStatus

import click
from mobilerun_core import AsyncMobilerun, Webhooks
from mobilerun_core.config import DEFAULT_WEBHOOK_EVENT
from mobilerun_core.models.webhooks import WebhookEndpoint
from mobilerun_sdk import ConflictError
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import MenuGroup, is_interactive
from mobilerun.cli.base.prompts import confirm_prompt, select_prompt
from mobilerun.cli.base.run import coro
from mobilerun.models.cli import SelectChoice


async def _endpoint_id(value: str | None, hooks: Webhooks) -> str:
    if value:
        return value
    if not is_interactive():
        raise click.UsageError("Missing required ID.")
    endpoints = [endpoint async for endpoint in hooks.list()]
    if not endpoints:
        click.echo("No webhooks. Create one: mobilerun webhook register <url>")
        raise click.exceptions.Exit(0)
    choices = [
        SelectChoice(
            e.id,
            f"{e.id[:8]}  {e.url or e.kind}  {', '.join(e.event_types) or 'all'}  {e.state}  {e.health}",
        )
        for e in endpoints
    ]
    selected = select_prompt("Select a webhook", choices)
    if selected is None:
        raise click.Abort()
    return selected


def _destination(url: str | None) -> str:
    if url is not None:
        return url
    if not is_interactive():
        raise click.UsageError("Missing required webhook URL.")
    return click.prompt("Webhook URL (http:// or https://…)", err=True)


def _metadata(endpoint: WebhookEndpoint) -> dict[str, object]:
    return {
        "id": endpoint.id,
        "kind": endpoint.kind,
        "state": endpoint.state,
        "health": endpoint.health,
        "url": endpoint.url,
        "event_types": endpoint.event_types,
    }


@click.group(cls=MenuGroup)
def webhook() -> None:
    """Manage cloud webhook endpoints."""


@webhook.command()
@click.argument("url", required=False)
@click.option(
    "--event-type",
    "event_types",
    multiple=True,
    default=(DEFAULT_WEBHOOK_EVENT,),
    help=f"Default: flow results ({DEFAULT_WEBHOOK_EVENT}). Repeat to specify other events.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output JSON, including the one-time secret on creation.",
)
@coro
async def register(
    url: str | None, event_types: tuple[str, ...], as_json: bool
) -> None:
    """Register URL unless a matching endpoint already exists."""
    destination = _destination(url)
    async with AsyncMobilerun() as run:
        hooks = run.webhooks
        endpoint = await hooks.find_by_url(destination)
        created = endpoint is None
        secret = None
        if endpoint is None:
            try:
                registration = await hooks.create(
                    url=destination, event_types=event_types
                )
                endpoint, secret = registration.endpoint, registration.secret
            except ConflictError:
                endpoint = await hooks.find_by_url(destination)
                if endpoint is None:
                    raise
                created = False
    data = _metadata(endpoint)
    data["created"] = created
    status = "Registered webhook" if created else "Webhook already registered"
    click.echo(f"{status}: {endpoint.id}", err=as_json)
    receives_results = (
        not endpoint.event_types or DEFAULT_WEBHOOK_EVENT in endpoint.event_types
    )
    if not created:
        missing_events = (
            set(event_types).difference(endpoint.event_types)
            if endpoint.event_types
            else set()
        )
        reason = None
        if endpoint.health == "blocked":
            reason = "the endpoint is blocked"
        elif endpoint.state != "ACTIVE":
            reason = f"the endpoint is {endpoint.state.lower()}"
        elif missing_events:
            reason = f"its filter excludes {', '.join(sorted(missing_events))}"
        if reason:
            message = f"Cannot reuse webhook: {reason}."
            click.echo(message, err=as_json)
            if as_json:
                click.echo(json.dumps({**data, "error": message}, ensure_ascii=False))
            raise click.exceptions.Exit(1)
    if created and secret is not None:
        notice = "Signing secret (shown once, store it now)"
        if as_json:
            click.echo(notice, err=True)
            data["secret"] = secret
        else:
            click.echo(f"{notice}: {secret}")
    elif created:
        click.echo(
            f'Signing secret unavailable (already issued); use client.webhooks.rotate_secret("{endpoint.id}") and update your receiver with the new secret.',
            err=as_json,
        )
    click.echo(f"Test it: mobilerun webhook ping {endpoint.id}", err=as_json)
    if receives_results:
        click.echo(
            "Use it as endpointId in a flow's webhooks.send step.",
            err=as_json,
        )
    if as_json:
        click.echo(json.dumps(data, ensure_ascii=False))


@webhook.command("list")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def list_webhooks(as_json: bool) -> None:
    """List endpoints with destination URLs."""
    async with AsyncMobilerun() as run:
        endpoints = [endpoint async for endpoint in run.webhooks.list()]
    if as_json:
        click.echo(json.dumps([_metadata(e) for e in endpoints], ensure_ascii=False))
    elif not endpoints:
        render.empty("webhooks")
    else:
        render.heading(len(endpoints), "webhook")
        show_kind = any(e.kind != "http" for e in endpoints)
        table = Table(box=None, padding=(0, 1), pad_edge=False)
        for i, e in enumerate(endpoints):
            fields = _fields(e, show_kind)
            if i == 0:
                for key in fields:
                    table.add_column(key, overflow="fold")
            table.add_row(*fields.values())
        render.message(table)


def _fields(endpoint: WebhookEndpoint, show_kind: bool) -> dict[str, Text]:
    colors = {
        "ACTIVE": "green",
        "healthy": "green",
        "failing": "yellow",
        "degraded": "yellow",
        "DISABLED": "red",
        "blocked": "red",
    }
    fields = {
        "ID": Text(endpoint.id),
        "URL": Text(endpoint.url or "—"),
        "Events": Text(", ".join(endpoint.event_types) or "all"),
        "State": Text(endpoint.state, style=colors.get(endpoint.state, "")),
        "Health": Text(endpoint.health, style=colors.get(endpoint.health, "")),
    }
    if show_kind:
        fields["Kind"] = Text(endpoint.kind)
    return fields


@webhook.command()
@click.argument("id", required=False)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def get(id: str | None, as_json: bool) -> None:
    """Inspect a webhook with its destination URL."""
    async with AsyncMobilerun() as run:
        endpoint_id = await _endpoint_id(id, run.webhooks)
        endpoint = await run.webhooks.connect(endpoint_id)
    if as_json:
        click.echo(json.dumps(_metadata(endpoint), ensure_ascii=False))
    else:
        grid = Table.grid(padding=(0, 1))
        grid.add_column(style="bold")
        grid.add_column(overflow="fold")
        for key, value in _fields(endpoint, endpoint.kind != "http").items():
            grid.add_row(key, value)
        render.message(Panel(grid, title="Webhook", expand=False))


@webhook.command()
@click.argument("id", required=False)
@coro
async def ping(id: str | None) -> None:
    """Send a signed test event and report the receiver's HTTP result."""
    async with AsyncMobilerun() as run:
        endpoint_id = await _endpoint_id(id, run.webhooks)
        success, status = await run.webhooks.ping(endpoint_id)
    click.echo(f"Ping sent to {endpoint_id}")
    if status is None:
        message = (
            "Delivered (no HTTP status reported)."
            if success
            else "Failed: no HTTP response from the receiver (possible network error or timeout)."
        )
    else:
        result = f"HTTP {status}"
        try:
            result += f" {HTTPStatus(status).phrase}"
        except ValueError:
            pass  # Nonstandard receiver status; keep the numeric code.
        message = (
            f"Delivered: {result}"
            if success
            else f"Failed: {result} (the receiver rejected the POST)"
        )
    click.echo(message)
    if not success:
        raise click.exceptions.Exit(1)


@webhook.command()
@click.argument("id", required=False)
@click.option("--yes", "-y", is_flag=True, help="Delete without prompting.")
@coro
async def delete(id: str | None, yes: bool) -> None:
    """Delete the specified endpoint."""
    async with AsyncMobilerun() as run:
        endpoint_id = await _endpoint_id(id, run.webhooks)
        if not yes:
            if not is_interactive():
                raise click.UsageError("Pass --yes to delete non-interactively.")
            if not confirm_prompt("Delete this webhook endpoint?", default=False):
                raise click.Abort()
        await run.webhooks.delete(endpoint_id)
    render.success("Webhook deleted.")
