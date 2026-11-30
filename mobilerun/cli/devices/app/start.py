import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import choose_app


@click.command()
@click.argument("package", required=False)
@device_command
async def start(
    package: str | None,
    device: AsyncDevice,
) -> None:
    """Launch an app by package name."""
    package = await choose_app(device, package)
    await device.start_app(package)
    render.success(f"{display_label(device.device_id)}: Started {package}")
