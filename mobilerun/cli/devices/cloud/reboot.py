import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label


@click.command()
@cloud_command
async def reboot(device: CloudDeviceHandle) -> None:
    """Reboot a cloud phone."""
    await device.reboot()
    render.success(f"Rebooted {display_label(device.device_id)}")
