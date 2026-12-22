import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import choose_app


@click.command()
@click.argument("package", required=False)
@device_command
async def uninstall(package: str | None, device: AsyncDevice) -> None:
    """Uninstall an app by package name."""
    package = await choose_app(device, package)
    await confirm_device_action(
        "device uninstall app", warning=" (app data will be deleted)"
    )
    await device.uninstall_app(package)
    render.success(f"Uninstalled {package} from {display_label(device.device_id)}")
