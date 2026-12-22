import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import require_text


@click.command("set")
@click.argument("locale", required=False)
@device_command
async def language_set(locale: str | None, device: AsyncDevice) -> None:
    """Set a locale such as de-DE."""
    locale = await require_text(locale, "Locale")
    await confirm_device_action("device set locale")
    await device.set_locale(locale)
    render.success(f"Language set to {locale} on {display_label(device.device_id)}")
