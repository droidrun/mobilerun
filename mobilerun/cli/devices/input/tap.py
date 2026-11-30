import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.coordinates import require_coordinate
from mobilerun.cli.devices.utils.labels import display_label


@click.command()
@click.argument("x", type=int, required=False)
@click.argument("y", type=int, required=False)
@device_command
async def tap(x: int | None, y: int | None, device: AsyncDevice) -> None:
    """Tap at screen coordinates."""
    x = await require_coordinate(x, "X coordinate")
    y = await require_coordinate(y, "Y coordinate")
    await device.tap(x, y)
    render.success(f"{display_label(device.device_id)}: Tapped ({x}, {y})")
