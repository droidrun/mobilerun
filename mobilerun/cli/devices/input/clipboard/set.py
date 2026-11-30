import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("set")
@click.argument("text", required=False)
@device_command
async def clipboard_set(text: str | None, device: AsyncDevice) -> None:
    """Set clipboard text on a cloud device."""
    if device.info().backend != "cloud":
        raise click.UsageError("Clipboard commands require a cloud device ID.")
    text = await require_text(text, "text")
    await device.set_clipboard(text)
    render.success(f"Clipboard set on {display_label(device.device_id)}")
