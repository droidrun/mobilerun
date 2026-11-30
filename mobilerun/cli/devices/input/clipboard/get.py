import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.devices.base.device import device_command


@click.command("get")
@device_command
async def clipboard_get(device: AsyncDevice) -> None:
    """Print clipboard text from a cloud device."""
    if device.info().backend != "cloud":
        raise click.UsageError("Clipboard commands require a cloud device ID.")
    click.echo(await device.get_clipboard())
