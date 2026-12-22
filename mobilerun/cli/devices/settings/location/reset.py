import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label


@click.command("reset")
@device_command
async def location_reset(device: AsyncDevice) -> None:
    """Reset the device location."""
    await confirm_device_action("device reset location")
    await device.reset_location()
    render.success(f"Location reset on {display_label(device.device_id)}")
