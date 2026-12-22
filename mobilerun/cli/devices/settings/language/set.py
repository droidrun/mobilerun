import click
from mobilerun_core import Device

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("set")
@click.argument("locale", required=False)
@device_command
async def language_set(locale: str | None, device: Device, approve: Approve) -> None:
    """Set a locale such as de-DE."""
    locale = await require_text(locale, "Locale")
    await approve("device.set_locale", {})
    await device.set_locale(locale)
    render.success(f"Language set to {locale} on {display_label(device.id)}")
