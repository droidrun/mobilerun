import click
from mobilerun_core import AppIdentity, Device

from mobilerun.cli.base import render
from mobilerun.cli.base.safety import STORAGE_BILLING, confirm_paid_action
from mobilerun.cli.devices.base.commands.source import SourceCommand
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.source import (
    select_source_async,
    source_arguments,
)
from mobilerun.core.workspace import Workspace


@click.command(cls=SourceCommand)
@click.argument("apk", required=False, type=click.Path(exists=True, dir_okay=False))
@click.option("--app-id", help="Install a workspace app by ID.")
@click.option("--reinstall", is_flag=True, help="Replace an existing installation")
@click.option("--grant/--no-grant", default=True, help="Grant runtime permissions")
@source_arguments("apk", "app_id")
@device_command
async def install(
    apk: str | None,
    app_id: str | None,
    reinstall: bool,
    grant: bool,
    device: Device,
    approve: Approve,
) -> None:
    """Install an app on a device."""
    base_url = click.get_current_context().params.get("base_url")
    apk, app_id = await select_source_async(apk, app_id, apps=True, base_url=base_url)
    if app_id and device.info().backend != "cloud":
        raise click.UsageError(
            "Workspace app IDs require a cloud device. "
            "Pass a local APK path instead of --app-id."
        )
    label = display_label(device.id)
    source: str | AppIdentity
    if app_id:
        app = await Workspace(base_url=base_url).get_app(app_id)
        source = app.identity
    elif apk is not None:
        if device.info().backend == "cloud":
            await confirm_paid_action(
                "Upload APK",
                yes=click.get_current_context().params.get("yes", False),
                billing=STORAGE_BILLING,
            )
        source = apk
    else:
        raise click.UsageError("Provide a local APK path or --app-id.")
    click.echo(f"Installing on {label}…", err=True)
    await approve("device.install_app", {})
    result = await device.install_app(
        source, reinstall=reinstall, grant_permissions=grant
    )
    identity = result.identity
    version = f" {identity.version_name}" if identity.version_name else ""
    render.success(f"{label}: Installed {identity.app_id}{version}")
