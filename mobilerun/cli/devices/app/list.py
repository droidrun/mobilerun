import json

import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.devices.base.device import device_command


@click.command("list")
@click.option("--system/--no-system", default=False, help="Include system apps")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@device_command
async def apps(
    system: bool,
    as_json: bool,
    device: AsyncDevice,
) -> None:
    """List installed apps."""
    app_list = await device.list_apps(include_system_apps=system)
    if as_json:
        json_rows = [
            {
                key: value
                for key, value in {
                    "app_id": app.identity.app_id,
                    "label": app.name,
                    "version_name": app.identity.version_name,
                    "version_code": app.identity.version_code,
                    "is_system_app": app.is_system_app,
                }.items()
                if value is not None
            }
            for app in app_list
        ]
        click.echo(json.dumps(json_rows, ensure_ascii=False))
        return
    if not app_list:
        render.empty("apps")
        return
    render.heading(len(app_list), "app")
    rows = []
    for app in app_list:
        label = app.name
        package = app.identity.app_id
        rows.append(
            [
                label or package,
                render.secondary(package if label and label != package else ""),
            ]
        )
    render.table(rows)
