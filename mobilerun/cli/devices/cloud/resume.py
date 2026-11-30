import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import billing_option
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models.billing import Billing


@click.command()
@billing_option(minimum=Billing.INCLUDED, operation="Resume cloud phone")
@cloud_command
async def resume(device: CloudDeviceHandle, billing: Billing) -> None:
    """Resume a stopped cloud phone."""
    record = await device.refresh()
    minimum = (
        Billing.INCLUDED if record.billing_strategy == "subscription" else Billing.PAID
    )
    BillingPolicy(billing).require(minimum, "Resume cloud phone")
    await device.resume()
    render.success(f"Resumed {display_label(device.device_id)}")
