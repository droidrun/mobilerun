import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import require_text


@click.command("rm")
@click.argument("remote", required=False)
@device_command
async def rm(remote: str | None, device: AsyncDevice) -> None:
    """Delete a file from a device."""
    remote = await require_text(remote, "remote")
    await confirm_device_action("device delete file")
    await device.delete_file(remote)
    render.success(f"Deleted {remote} from {display_label(device.device_id)}")
