import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import choose_app


@click.command()
@click.argument("package", required=False)
@device_command
async def uninstall(package: str | None, device: Device, approve: Approve) -> None:
    """Uninstall an app by package name."""
    package = await choose_app(device, package)
    await approve("device.uninstall_app", {})
    await device.uninstall_app(package)
    render.success(f"Uninstalled {package} from {display_label(device.id)}")
