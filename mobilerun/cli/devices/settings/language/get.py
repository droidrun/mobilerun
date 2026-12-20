import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command


@click.command("get")
@device_command
async def language_get(device: Device) -> None:
    """Print the device language."""
    render.kv([("Language", await device.get_locale())])
