import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label


@click.command()
@cloud_command
async def stop(device: CloudDeviceHandle) -> None:
    """Stop a cloud phone without deleting it."""
    await device.stop()
    render.success(f"Stopped {display_label(device.device_id)}")
