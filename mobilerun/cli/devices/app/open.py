import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.pickers import require_text


@click.command("open")
@click.argument("url", required=False)
@device_command
async def open_url(url: str | None, device: AsyncDevice) -> None:
    """Open a URL or deep link."""
    url = await require_text(url, "URL")
    await device.open_deep_link(url)
    render.success(f"Opened {url} on {display_label(device.device_id)}")
