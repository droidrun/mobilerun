import json
from dataclasses import asdict

import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command


@click.command("list")
@click.argument("directory", required=False, default="/sdcard/Download")
@click.option("--json", "as_json", is_flag=True)
@device_command
async def list_command(directory: str, as_json: bool, device: AsyncDevice) -> None:
    """List files on a device."""
    entries = await device.list_files(directory)
    if as_json:
        click.echo(json.dumps([asdict(entry) for entry in entries], default=str))
    elif not entries:
        render.empty("files")
    else:
        render.heading(len(entries), "file")
        render.table([[entry.path] for entry in entries])
