import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command


@click.command("get")
@device_command
async def timezone_get(device: AsyncDevice) -> None:
    """Print the IANA timezone."""
    value = await device.get_timezone()
    render.kv([("Timezone", value if value is not None else "Not available")])
