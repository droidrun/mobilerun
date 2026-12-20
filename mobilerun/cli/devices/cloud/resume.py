import click

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.approval import AsyncHitlGate
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.clients.cloud.transport.client import AsyncMobilerun


@click.command(short_help="Start a stopped phone.")
@cloud_command
async def resume(
    client: AsyncMobilerun, device_id: str, approve: AsyncHitlGate
) -> None:
    """Turn a stopped phone back on (included phone credits first; then prepaid credits and permitted overage)."""
    await approve("device.resume", {"device_id": device_id, "may_be_charged": True})
    await client.with_options(max_retries=0).devices.resume(device_id)
    render.success(f"Resumed {display_label(device_id)}")
