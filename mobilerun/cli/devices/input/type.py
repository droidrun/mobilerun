import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("type")
@click.argument("text", required=False)
@click.option("--clear", is_flag=True, default=False, help="Clear field before typing")
@device_command
async def type_text(text: str | None, clear: bool, device: Device) -> None:
    """Type text into the currently focused field. Use 'tap' first to focus."""
    text = await require_text(text, "text")
    if not await device.type(text, clear=clear):
        raise click.ClickException("Failed to type text")
    render.success(f"{display_label(device.id)}: Typed text")
