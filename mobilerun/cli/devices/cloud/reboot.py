import json

import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import paid
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.utils.labels import display_label
from mobilerun.models.billing import Billing


@paid(Billing("phone minutes"))
@click.command(short_help="Restart running phone; resume if stopped.")
@cloud_command
async def reboot(device: CloudDeviceHandle, as_json: bool) -> None:
    """Restart a running cloud phone or start it again if stopped."""
    await device.reboot()
    if as_json:
        click.echo(json.dumps({"id": device.device_id, "status": "rebooted"}))
    else:
        render.success(f"Rebooted {display_label(device.device_id)}")
