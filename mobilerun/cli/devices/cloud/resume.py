import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label


@click.command(short_help="Start stopped phone (charges may apply).")
@cloud_command
async def resume(device: CloudDeviceHandle) -> None:
    """Turn a stopped phone back on (charges may apply)."""
    await device.resume()
    render.success(f"Resumed {display_label(device.device_id)}")
