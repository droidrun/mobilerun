import click

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.approval import AsyncHitlGate
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.clients.cloud.transport.client import AsyncMobilerun


@click.command(short_help="Permanently delete phone and its data.")
@cloud_command
async def terminate(
    client: AsyncMobilerun, device_id: str, approve: AsyncHitlGate
) -> None:
    """Permanently delete a cloud phone and its data."""
    label = display_label(device_id)
    if is_interactive():
        render.warn(f"This permanently deletes {label} and its data.")
    await approve("device.terminate", {"device_id": device_id})
    await client.with_options(max_retries=0).devices.terminate(device_id)
    render.success(f"Terminated {label}")
