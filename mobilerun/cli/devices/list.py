import json

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import billing_option
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.utils.connection.discovery import discover_devices
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.settings import get_settings


@click.command("list")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@click.option(
    "--cloud", is_flag=True, default=False, help="Only list Mobilerun cloud devices"
)
@click.option(
    "--base-url",
    default=None,
    help=f"Cloud API base URL (default {get_settings().MOBILERUN_CLOUD_BASE_URL})",
)
@billing_option
@coro
async def devices(
    cloud: bool, base_url: str | None, billing: str, as_json: bool
) -> None:
    """List local Android inventory and authenticated cloud devices."""
    # Keep the CLI option; core listings are read-only in either billing mode.
    items = await discover_devices(local=not cloud, base_url=base_url, strict=cloud)
    default = ConfigLoader.load(None).device.serial
    if as_json:
        payload = [
            {
                "id": item.device_id,
                "source": "cloud" if item.backend == "cloud" else "local",
                "default": item.device_id == default,
                **(
                    {"name": item.name, "state": item.state, "type": item.device_type}
                    if item.backend == "cloud"
                    else {"state": item.state}
                ),
            }
            for item in items
        ]
        click.echo(json.dumps(payload, ensure_ascii=False))
        return
    local_items = [item for item in items if item.backend != "cloud"]
    cloud_items = [item for item in items if item.backend == "cloud"]
    if not cloud:
        if local_items:
            render.heading(len(local_items), "local device")
            render.table(
                [
                    [
                        render.secondary(
                            ("★ " if item.device_id == default else "") + item.device_id
                        ),
                        render.secondary(item.state),
                    ]
                    for item in local_items
                ]
            )
        else:
            render.empty("local devices")
    if cloud or cloud_items:
        if not cloud:
            click.echo()
        if not cloud_items:
            render.empty("cloud devices")
            return
        render.heading(len(cloud_items), "cloud device")
        render.table(
            [
                [
                    ("★ " if item.device_id == default else "")
                    + (item.name or item.device_id),
                    render.secondary(item.device_id) if item.name else "",
                    render.status(item.state),
                    render.secondary(item.device_type),
                ]
                for item in cloud_items
            ]
        )
