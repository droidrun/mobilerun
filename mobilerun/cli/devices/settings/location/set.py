import math

import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import PromptingArgument
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label


def _finite_coordinate(
    ctx: click.Context, param: click.Parameter, value: float
) -> float:
    if not math.isfinite(value):
        raise click.BadParameter("must be a finite number", ctx, param)
    return value


@click.command("set")
@click.argument(
    "latitude",
    cls=PromptingArgument,
    type=click.FloatRange(-90, 90),
    callback=_finite_coordinate,
)
@click.argument(
    "longitude",
    cls=PromptingArgument,
    type=click.FloatRange(-180, 180),
    callback=_finite_coordinate,
)
@device_command
async def location_set(
    latitude: float, longitude: float, device: Device, approve: Approve
) -> None:
    """Set latitude and longitude."""
    await approve("device.set_location")
    await device.set_location(latitude, longitude)
    render.success(
        f"Location set to {latitude}, {longitude} on {display_label(device.id)}"
    )
