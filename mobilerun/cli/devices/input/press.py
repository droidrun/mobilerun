import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import select_prompt_async
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.labels import display_label
from mobilerun.config.settings import BUTTONS
from mobilerun.models.cli import SelectChoice


@click.command()
@click.argument(
    "button",
    required=False,
    type=click.Choice(BUTTONS, case_sensitive=False),
)
@device_command
async def press(button: str | None, device: AsyncDevice) -> None:
    """Press a system button."""
    if button is None:
        if not is_interactive():
            raise click.UsageError("Missing argument 'BUTTON'.")
        button = await select_prompt_async(
            "Button", [SelectChoice(key, key) for key in BUTTONS]
        )
        if button is None:
            raise click.exceptions.Exit(0)
    await device.key(button)
    render.success(f"{display_label(device.device_id)}: Pressed {button}")
