import json

import click
from mobilerun_core.domains import CloudDevices

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.devices.utils.approval import AsyncHitlGate
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.clients.cloud.transport.client import AsyncMobilerun


@click.command(short_help="Show whether phone is running or stopped.")
@click.option("--json", "as_json", is_flag=True)
@cloud_command
async def status(
    client: AsyncMobilerun, device_id: str, approve: AsyncHitlGate, as_json: bool
) -> None:
    """Show whether a cloud phone is running or stopped."""
    async with await CloudDevices(client=client).get(device_id) as phone:
        info = phone.info()
    if as_json:
        click.echo(
            json.dumps(
                {
                    "id": info.id,
                    "name": info.name,
                    "platform": info.platform,
                    "state": info.state,
                    "type": info.type,
                    "billing_strategy": info.billing_strategy,
                    "stop_reason": info.stop_reason,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    else:
        name = info.name
        label = display_label(device_id)
        render.table(
            [
                [
                    name or label,
                    render.status(info.state),
                    render.secondary(label) if name else "",
                ]
            ]
        )
