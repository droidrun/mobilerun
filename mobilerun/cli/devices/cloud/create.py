"""Create and retain a cloud phone."""

import asyncio
import json
import sys
from contextlib import redirect_stdout
from typing import get_args

import click
from mobilerun_core import AsyncMobilerun, DeviceType
from mobilerun_sdk.types import DeviceCreateParams

from mobilerun.cli.base import choices, render
from mobilerun.cli.base.billing import paid
from mobilerun.cli.base.errors import render_annotated_cancellation
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import select_prompt_async
from mobilerun.cli.devices.base.device import run_command
from mobilerun.cli.utils.country import country_code
from mobilerun.clients.cloud.billing.creation_outcome import report_unknown_creation
from mobilerun.models.billing import Billing, PhonePlan


@paid(Billing("phone minutes", plans=get_args(PhonePlan)))
@click.command(short_help="Create a cloud phone.")
@click.option("--name", help="Name for the new phone.")
@click.option(
    "--device-type",
    type=click.Choice(get_args(DeviceType)),
    default="android_cloud_phone",
    show_default=True,
)
@click.option("--country", type=country_code, help="Two-letter country code.")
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
@run_command
async def create(
    run: AsyncMobilerun,
    name: str | None,
    plan: PhonePlan | None,
    device_type: DeviceType,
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
    fields: DeviceCreateParams = {
        "device_type": device_type,
        "proxy": {"connect": {"id": proxy}},
    }
    if name is not None:
        fields["name"] = name
    if plan is not None:
        fields["billing"] = plan
    if country is not None:
        fields["body_country"] = country
    if locale is not None:
        fields["locale"] = locale
    if timezone is not None:
        fields["timezone"] = timezone
    if android_version is not None:
        fields["android_version"] = android_version
    if apps:
        fields["apps"] = apps
    if template is not None:
        fields["template"] = template
    with render_annotated_cancellation(), report_unknown_creation():
        phone = await run.devices.create_cloud(
            keep=True, ready_timeout=ready_timeout, **fields
        )
    info = phone.info()
    if as_json:
        click.echo(json.dumps({"id": info.id, "name": info.name, "state": info.state}))
    else:
        render.success(
            f"Created {info.id} ({info.name or 'unnamed'}, {info.state or 'unknown'})"
        )
