import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import require_text


@click.command("set")
@click.argument("latitude", type=float, required=False)
@click.argument("longitude", type=float, required=False)
@device_command
async def location_set(
    latitude: float | None, longitude: float | None, device: AsyncDevice
) -> None:
    """Set latitude and longitude."""
    if latitude is None:
        latitude = click.FLOAT.convert(await require_text(None, "Latitude"), None, None)
    if longitude is None:
        longitude = click.FLOAT.convert(
            await require_text(None, "Longitude"), None, None
        )
    await confirm_device_action("device set location")
    await device.set_location(latitude, longitude)
    render.success(
        f"Location set to {latitude}, {longitude} on {display_label(device.device_id)}"
    )
