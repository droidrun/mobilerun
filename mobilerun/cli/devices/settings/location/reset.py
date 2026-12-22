import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label


@click.command("reset")
@device_command
async def location_reset(device: Device, approve: Approve) -> None:
    """Reset the device location."""
    await approve("device.reset_location", {})
    await device.reset_location()
    render.success(f"Location reset on {display_label(device.id)}")
