"""Create and retain a cloud phone."""

import asyncio
import json
import sys
from contextlib import redirect_stdout
from typing import get_args

import click
from mobilerun_core import AsyncMobilerun, CloudPlan, ConnectProxyRef, DeviceType

from mobilerun.cli.base import choices, render
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import select_prompt_async
from mobilerun.cli.devices.base.device import run_command


@click.command(short_help="Create a cloud phone.")
@click.option("--name", help="Name for the new phone.")
@click.option("--plan", type=click.Choice(get_args(CloudPlan)))
@click.option("--device-type", type=click.Choice(get_args(DeviceType)))
@click.option("--country", help="Two-letter country code.")
@click.option("--locale")
@click.option("--timezone")
@click.option("--android-version", type=click.IntRange(min=1))
@click.option("--app", "apps", multiple=True, help="App reference; repeat as needed.")
@click.option("--template")
@click.option("--proxy", help="Required Connect proxy ID.")
@click.option(
    "--ready-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=300.0,
    show_default=True,
)
@click.option("--json", "as_json", is_flag=True)
@run_command
async def create(
    run: AsyncMobilerun,
    name: str | None,
    plan: CloudPlan | None,
    device_type: DeviceType | None,
    country: str | None,
    locale: str | None,
    timezone: str | None,
    android_version: int | None,
    apps: tuple[str, ...],
    template: str | None,
    proxy: str | None,
    ready_timeout: float,
    as_json: bool,
) -> None:
    """Create a new cloud phone (included phone credits first; then prepaid credits and permitted overage)."""
    if not proxy:
        if not is_interactive():
            raise click.UsageError("Missing required option '--proxy'.")
        ctx = click.get_current_context()
        proxy_choices = await asyncio.to_thread(choices.proxies, ctx, usable_only=True)
        if not proxy_choices:
            raise click.ClickException(
                "No Connect proxy found. Create one first: mobilerun proxy create --country de"
            )
        with redirect_stdout(sys.stderr):
            proxy = await select_prompt_async("Connect proxy", proxy_choices)
        if not proxy:
            raise click.exceptions.Exit(0)
    phone = await complete_checkout(
        run.create_cloud(
            name=name,
            plan=plan,
            device_type=device_type,
            country=country,
            locale=locale,
            timezone=timezone,
            android_version=android_version,
            apps=apps or None,
            template=template,
            proxy=ConnectProxyRef(id=proxy),
            keep=True,
            ready_timeout=ready_timeout,
        )
    )
    info = phone.info()
    if as_json:
        click.echo(
            json.dumps({"id": info.device_id, "name": info.name, "state": info.state})
        )
    else:
        render.success(
            f"Created {info.device_id} ({info.name or 'unnamed'}, {info.state or 'unknown'})"
        )
