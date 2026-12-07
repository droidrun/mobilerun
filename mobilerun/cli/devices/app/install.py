import click
from mobilerun_core import AppIdentity, AsyncDevice

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import billing_option
from mobilerun.cli.devices.base.commands.source import SourceCommand
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.source import (
    select_source_async,
    source_arguments,
)
from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.core.workspace import Workspace
from mobilerun.models.billing import Billing


@click.command(cls=SourceCommand)
@click.argument("apk", required=False, type=click.Path(exists=True, dir_okay=False))
@click.option("--app-id", help="Install a workspace app by ID.")
@click.option("--reinstall", is_flag=True, help="Replace an existing installation")
@click.option("--grant/--no-grant", default=True, help="Grant runtime permissions")
@billing_option
@source_arguments("apk", "app_id")
@device_command
async def install(
    apk: str | None,
    app_id: str | None,
    reinstall: bool,
    grant: bool,
    billing: Billing,
    device: AsyncDevice,
) -> None:
    """Install an app on a device."""
    apk, app_id = await select_source_async(apk, app_id, apps=True)
    if app_id and device.info().backend != "cloud":
        raise click.UsageError(
            "Workspace app IDs require a cloud device. "
            "Pass a local APK path instead of --app-id."
        )
    label = display_label(device.device_id)
    source: str | AppIdentity
    if app_id:
        app = await Workspace(billing=billing).get_app(app_id)
        source = app.identity
    elif apk is not None:
        if device.info().backend == "cloud":
            BillingPolicy(billing).require(Billing.PAID, "Install phone app")
            click.echo("Uploading this APK may incur storage charges.", err=True)
        source = apk
    else:
        raise click.UsageError("Provide a local APK path or --app-id.")
    click.echo(f"Installing on {label}…", err=True)
    result = await device.install_app(
        source, reinstall=reinstall, grant_permissions=grant
    )
    identity = result.identity
    version = f" {identity.version_name}" if identity.version_name else ""
    render.success(f"{label}: Installed {identity.app_id}{version}")
