import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.devices.base.device import device_command
from mobilerun.core.screen import ScreenProvider
from mobilerun.logs.progress import log_progress_to_stderr
from mobilerun.models.screen.options import ScreenOptions


@click.command()
@click.option("--raw", is_flag=True, help="Print the unmodified tree.")
@device_command
async def ui(raw: bool, device: AsyncDevice) -> None:
    """Print the UI accessibility tree with element bounds for targeting."""
    log_progress_to_stderr()
    provider = ScreenProvider(device, options=ScreenOptions(detail="concise"))
    screen = (await provider.observe()).ui
    tree = screen.formatted_text
    click.echo(tree if raw else "\n".join(f"  {line}" for line in tree.split("\n")))
    phone_state = screen.phone_state
    if device.info().backend == "visual-remote":
        phone_state = {
            "observationMode": "screenshot_only",
            "accessibilityTree": False,
        }
    if phone_state:
        click.echo(f"\nPhone state: {phone_state}")
