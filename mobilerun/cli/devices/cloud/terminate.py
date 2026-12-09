import click
from mobilerun_core import CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.labels import display_label


@click.command(short_help="Permanently delete phone and its data.")
@cloud_command
async def terminate(device: CloudDeviceHandle) -> None:
    """Permanently delete a cloud phone and its data."""
    label = display_label(device.device_id)
    if is_interactive():
        render.warn(f"This permanently deletes {label} and its data.")
    await device.terminate()
    render.success(f"Terminated {label}")
