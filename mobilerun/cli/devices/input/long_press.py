import click
from mobilerun_core import AsyncDevice, UnsupportedOperation

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.coordinates import require_coordinate
from mobilerun.cli.devices.utils.labels import display_label


@click.command("long-press")
@click.argument("x", type=int, required=False)
@click.argument("y", type=int, required=False)
@device_command
async def long_press(x: int | None, y: int | None, device: AsyncDevice) -> None:
    """Long press at screen coordinates."""
    if not device.supports("swipe"):
        raise UnsupportedOperation(
            verb="swipe",
            backend=device.info().backend,
            reason="long-press requires a swipe in place",
        )
    x = await require_coordinate(x, "X coordinate")
    y = await require_coordinate(y, "Y coordinate")
    await device.swipe(x, y, x, y, ms=1000)
    render.success(f"{display_label(device.device_id)}: Long pressed ({x}, {y})")
