import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label


@click.command(short_help="Restart running phone; resume if stopped.")
@cloud_command
async def reboot(device: CloudDeviceHandle) -> None:
    """Restart a running phone; use resume for a stopped phone."""
    await device.reboot()
    render.success(f"Rebooted {display_label(device.device_id)}")
