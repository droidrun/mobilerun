"""Rename an existing cloud phone without opening a device connection."""

import json

import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.commands.rename import RenameCommand
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import require_text


@click.command(cls=RenameCommand)
@click.option("--json", "as_json", is_flag=True)
@cloud_command
@click.argument("name", required=False)
async def rename(device: CloudDeviceHandle, name: str | None, as_json: bool) -> None:
    """Rename a cloud phone."""
    name = (await require_text(name, "Name")).strip()
    if not name:
        raise click.UsageError("NAME must not be empty.")
    await confirm_device_action("device rename")
    await device.rename(name)
    label = display_label(device.device_id)
    if as_json:
        click.echo(json.dumps({"id": label, "name": name}))
    else:
        render.success(f"Renamed {label} to {name}")
