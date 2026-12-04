import click
from mobilerun_core import AsyncDevice, UnsupportedOperation

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("set")
@click.argument("text", required=False)
@device_command
async def clipboard_set(text: str | None, device: AsyncDevice) -> None:
    """Set the device's clipboard text."""
    if text is None and not device.supports("set_clipboard"):
        raise UnsupportedOperation(
            verb="set_clipboard",
            backend=device.info().backend,
            reason="the connected device does not advertise clipboard writes",
        )
    text = await require_text(text, "text")
    await device.set_clipboard(text)
    render.success(f"Clipboard set on {display_label(device.device_id)}")
