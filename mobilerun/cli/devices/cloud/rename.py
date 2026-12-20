"""Rename an existing cloud phone without opening a device connection."""

import json

import click

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.commands.rename import RenameCommand
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.approval import AsyncHitlGate
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text
from mobilerun.clients.cloud.transport.client import AsyncMobilerun


@click.command(cls=RenameCommand)
@click.option("--json", "as_json", is_flag=True)
@cloud_command
@click.argument("name", required=False)
async def rename(
    client: AsyncMobilerun,
    device_id: str,
    approve: AsyncHitlGate,
    name: str | None,
    as_json: bool,
) -> None:
    """Rename a cloud phone."""
    name = (await require_text(name, "Name")).strip()
    if not name:
        raise click.UsageError("NAME must not be empty.")
    await approve("device.rename", {"device_id": device_id})
    await client.with_options(max_retries=0).devices.set_name(device_id, name=name)
    label = display_label(device_id)
    if as_json:
        click.echo(json.dumps({"id": label, "name": name}))
    else:
        render.success(f"Renamed {label} to {name}")
