import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("set")
@click.argument("timezone", required=False)
@device_command
async def timezone_set(timezone: str | None, device: Device, approve: Approve) -> None:
    """Set the IANA timezone."""
    timezone = await require_text(timezone, "Timezone")
    await approve("device.set_timezone", {})
    await device.set_timezone(timezone)
    render.success(f"Timezone set to {timezone} on {display_label(device.id)}")
