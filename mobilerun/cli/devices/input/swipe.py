import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.coordinates import require_coordinate
from mobilerun.cli.devices.utils.labels import display_label


@click.command("swipe")
@click.argument("x1", type=int, required=False)
@click.argument("y1", type=int, required=False)
@click.argument("x2", type=int, required=False)
@click.argument("y2", type=int, required=False)
@click.option(
    "--duration", type=float, default=1.0, show_default=True, help="Duration in seconds"
)
@device_command
async def swipe_cmd(
    x1: int | None,
    y1: int | None,
    x2: int | None,
    y2: int | None,
    duration: float,
    device: AsyncDevice,
) -> None:
    """Swipe from (x1, y1) to (x2, y2)."""
    x1 = await require_coordinate(x1, "X coordinate (start)")
    y1 = await require_coordinate(y1, "Y coordinate (start)")
    x2 = await require_coordinate(x2, "X coordinate (end)")
    y2 = await require_coordinate(y2, "Y coordinate (end)")
    await device.swipe(x1, y1, x2, y2, ms=int(duration * 1000))
    render.success(
        f"{display_label(device.device_id)}: Swiped ({x1}, {y1}) -> ({x2}, {y2})"
    )
