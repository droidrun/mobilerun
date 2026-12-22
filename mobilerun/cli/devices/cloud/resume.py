import json

import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import paid
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.utils.labels import display_label
from mobilerun.models.billing import Billing


@paid(Billing("phone minutes"))
@click.command(short_help="Start a stopped phone.")
@cloud_command
async def resume(device: CloudDeviceHandle, as_json: bool) -> None:
    """Turn a stopped phone back on (included phone credits first; then prepaid credits and permitted overage)."""
    await device.resume()
    if as_json:
        click.echo(json.dumps({"id": device.device_id, "status": "resumed"}))
    else:
        render.success(f"Resumed {display_label(device.device_id)}")
