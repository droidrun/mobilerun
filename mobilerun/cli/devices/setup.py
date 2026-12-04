"""Install and enable Android Portal using core's approval gate."""

import click
from mobilerun_core import AsyncMobilerun, HitlDenied

from mobilerun.cli.base import render
from mobilerun.cli.base.errors import render_error
from mobilerun.cli.devices.base.device import run_command
from mobilerun.cli.devices.utils.targets import classify_target, serial_or_option
from mobilerun.config.loader import ConfigLoader
from mobilerun.version import __version__


@click.command()
@click.argument("serial", metavar="[DEVICE]", required=False, envvar="ANDROID_SERIAL")
@click.option("--device", "-d", "device_option")
@click.option("--config", type=click.Path(exists=True, dir_okay=False))
@click.option("--path", help="Path to a local Mobilerun Portal APK.")
@click.option("--portal-version", "-pv", help="Specific Portal version to install.")
@click.option(
    "--latest",
    is_flag=True,
    help="Install latest Portal instead of compatible version.",
)
@click.option("--debug", is_flag=True, help="Enable verbose debug logging")
@run_command
async def setup(
    run: AsyncMobilerun,
    serial: str | None,
    device_option: str | None,
    config: str | None,
    path: str | None,
    portal_version: str | None,
    latest: bool,
    debug: bool,
) -> None:
    """Install and enable the Mobilerun Portal on an Android device over ADB."""
    if sum((path is not None, portal_version is not None, latest)) > 1:
        raise click.UsageError(
            "Choose at most one of --path, --portal-version, or --latest."
        )
    serial = (
        serial_or_option(serial, device_option)
        or ConfigLoader.load(config).device.serial
    )
    if not serial or classify_target(serial) != "android":
        raise click.ClickException("device setup requires an Android ADB serial.")
    try:
        result = await run.local.setup_portal(
            serial,
            client_version=__version__,
            apk_path=path,
            portal_version=portal_version,
            latest=latest,
        )
    except HitlDenied as exc:
        raise click.ClickException(exc.reason or "Portal setup denied.") from exc
    except Exception as exc:
        render_error(exc, debug=debug)
        raise click.exceptions.Exit(1) from exc

    if result.success:
        render.success(
            "Setup complete! The Mobilerun Portal is now installed and ready to use."
        )
    elif result.facts.get("manual_needed"):
        package = result.facts.get("package", "Mobilerun Portal")
        render.warn(
            f"APK installation complete! Please manually enable {package} in Android accessibility settings."
        )
        raise click.exceptions.Exit(1)
    else:
        raise click.ClickException(
            "Setup failed. Run 'mobilerun doctor' for diagnostics."
        )
