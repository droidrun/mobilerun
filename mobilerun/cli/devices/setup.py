"""Install and enable Android Portal using core's approval gate."""

import click
from mobilerun_core import AsyncMobilerun, HitlDenied

from mobilerun.cli.base import render
from mobilerun.cli.base.errors import render_error
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import SelectChoice, select_prompt_async
from mobilerun.cli.devices.base.device import run_command
from mobilerun.cli.devices.utils.connection.adb import adb_missing, adb_missing_message
from mobilerun.cli.devices.utils.connection.discovery import discover_devices
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.targets import classify_target, serial_or_option
from mobilerun.config.loader import ConfigLoader
from mobilerun.version import __version__


@click.command(
    short_help="Install Portal on a local Android phone; cloud phones don't need it."
)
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
    """Install the Mobilerun Portal app on a local Android phone (once per phone; cloud phones don't need it)."""
    if sum((path is not None, portal_version is not None, latest)) > 1:
        raise click.UsageError(
            "Choose at most one of --path, --portal-version, or --latest."
        )
    serial = (
        serial_or_option(serial, device_option)
        or ConfigLoader.load(config).device.serial
    )
    if serial and classify_target(serial) != "android":
        raise click.ClickException(
            "Cloud phones/iOS devices don't need `mobilerun device setup`."
        )
    if adb_missing():
        raise click.ClickException(adb_missing_message())
    if not serial:
        inventory = await discover_devices(run=run, cloud=False)
        devices = [
            item
            for item in inventory
            if item.backend == "local-android-adb" and item.ready
        ]
        if not devices and any(
            item.backend == "local-android-adb"
            and item.state in {"unauthorized", "offline"}
            for item in inventory
        ):
            raise click.ClickException(
                "Phone found but not authorized: accept the USB debugging prompt on the phone."
            )
        if is_interactive() and len(devices) == 1:
            serial = devices[0].device_id
            click.echo(f"Using {display_label(serial)}", err=True)
        elif is_interactive() and devices:
            serial = await select_prompt_async(
                "Select a device",
                [
                    SelectChoice(item.device_id, display_label(item.device_id))
                    for item in devices
                ],
            )
            if serial is None:
                raise click.exceptions.Exit(0)
        elif devices:
            raise click.ClickException(
                f"Found {len(devices)} Android device(s); pass DEVICE "
                "(e.g. mobilerun device setup emulator-5554)."
            )
    if not serial:
        raise click.ClickException(
            "No Android device found over ADB. Plug in a phone with USB debugging enabled "
            "(or run `adb connect IP:PORT`), then run `mobilerun device setup`. "
            "Cloud phones don't need setup."
        )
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
