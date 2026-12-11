import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label


@click.command(short_help="Start a stopped phone.")
@cloud_command
async def resume(device: CloudDeviceHandle) -> None:
    """Turn a stopped phone back on (included phone credits first; then prepaid credits and permitted overage)."""
    await device.resume()
    render.success(f"Resumed {display_label(device.device_id)}")
