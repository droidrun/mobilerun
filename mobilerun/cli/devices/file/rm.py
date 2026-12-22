import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("rm")
@click.argument("remote", required=False)
@device_command
async def rm(remote: str | None, device: Device, approve: Approve) -> None:
    """Delete a file from a device."""
    remote = await require_text(remote, "remote")
    await approve("device.delete_file", {})
    await device.delete_file(remote)
    render.success(f"Deleted {remote} from {display_label(device.id)}")
