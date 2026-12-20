import click
from mobilerun_core import Device

from mobilerun.cli.devices.base.device import device_command


@click.command("get")
@device_command
async def clipboard_get(device: Device) -> None:
    """Print the device's clipboard text."""
    click.echo(await device.get_clipboard())
