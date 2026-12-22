import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import require_text


@click.command("set")
@click.argument("timezone", required=False)
@device_command
async def timezone_set(timezone: str | None, device: AsyncDevice) -> None:
    """Set the IANA timezone."""
    timezone = await require_text(timezone, "Timezone")
    await confirm_device_action("device set timezone")
    await device.set_timezone(timezone)
    render.success(f"Timezone set to {timezone} on {display_label(device.device_id)}")
