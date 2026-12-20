import click
from mobilerun_core.domains.cloud import CloudClient

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.approval import AsyncHitlGate
from mobilerun.cli.devices.utils.labels import display_label


@click.command(short_help="Restart running phone; resume if stopped.")
@cloud_command
async def reboot(client: CloudClient, device_id: str, approve: AsyncHitlGate) -> None:
    """Restart a running phone; use resume for a stopped phone."""
    await approve("device.reboot", {"device_id": device_id})
    await client.with_options(max_retries=0).devices.reboot(device_id)
    render.success(f"Rebooted {display_label(device_id)}")
