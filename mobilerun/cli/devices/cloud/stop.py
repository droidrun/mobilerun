import click

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.approval import AsyncHitlGate
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.clients.cloud.transport.client import AsyncMobilerun


@click.command(short_help="Turn off phone; keep it and its data.")
@cloud_command
async def stop(client: AsyncMobilerun, device_id: str, approve: AsyncHitlGate) -> None:
    """Turn a phone off; keep the phone and its data."""
    await approve("device.stop", {"device_id": device_id})
    await client.with_options(max_retries=0).devices.stop(device_id)
    render.success(f"Stopped {display_label(device_id)}")
