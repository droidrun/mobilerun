import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label


@click.command(short_help="Turn off phone; keep it and its data.")
@cloud_command
async def stop(device: CloudDeviceHandle) -> None:
    """Turn a phone off; keep the phone and its data."""
    await confirm_device_action("device stop")
    await device.stop()
    render.success(f"Stopped {display_label(device.device_id)}")
