import json

import click
from mobilerun_core import AsyncMobilerun, CloudDeviceHandle

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import cloud_command
from mobilerun.cli.utils.labels import display_label


@click.command(short_help="Show whether phone is running or stopped.")
@click.option("--json", "as_json", is_flag=True)
@cloud_command
async def status(device: CloudDeviceHandle, run: AsyncMobilerun, as_json: bool) -> None:
    """Show whether a cloud phone is running or stopped."""
    info = await device.refresh()
    if as_json:
        click.echo(
            json.dumps(
                {
                    "id": info.id,
                    "name": info.name,
                    "platform": info.platform,
                    "state": info.state,
                    "type": info.type,
                    "billing_strategy": (
                        await run.client.devices.retrieve(device.device_id)
                    ).billing_strategy,
                    "stop_reason": info.stop_reason,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    else:
        name = info.name
        label = display_label(device.device_id)
        render.table(
            [
                [
                    name or label,
                    render.status(info.state),
                    render.secondary(label) if name else "",
                ]
            ]
        )
