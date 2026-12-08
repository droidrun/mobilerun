import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import billing_option
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.models.billing import Billing


@click.command()
@billing_option(operation="cli.device_resume")
@cloud_command
async def resume(device: CloudDeviceHandle, billing: Billing) -> None:
    """Resume a stopped cloud phone (paid billing required)."""
    await device.resume()
    render.success(f"Resumed {display_label(device.device_id)}")
