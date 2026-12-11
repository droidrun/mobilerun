import os
import tempfile

import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.devices.base.device import device_command


@click.command()
@device_command
async def screenshot(device: AsyncDevice) -> None:
    """Take a screenshot and print the saved file path to stdout."""
    png_bytes = await device.screenshot_bytes()
    fd, path = tempfile.mkstemp(prefix="mobilerun_", suffix=".png")
    try:
        os.write(fd, png_bytes)
    finally:
        os.close(fd)
    click.echo(path)
