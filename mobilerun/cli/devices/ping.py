"""Read Android Portal reachability through core."""

import click
from mobilerun_core import AsyncMobilerun, PortalError, PortalUnavailable
from mobilerun_core.errors import LocalValidationError

from mobilerun.cli.base import render
from mobilerun.cli.base.errors import render_error
from mobilerun.cli.devices.base.device import run_command
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.targets import classify_target, serial_or_option
from mobilerun.config.loader import ConfigLoader


@click.command()
@click.argument("serial", metavar="[DEVICE]", required=False, envvar="ANDROID_SERIAL")
@click.option("--device", "-d", "device_option")
@click.option("--tcp/--no-tcp", default=None, help="Use TCP for Android ADB.")
@click.option("--config", type=click.Path(exists=True, dir_okay=False))
@click.option("--debug/--no-debug", default=None, help="Enable verbose debug logging")
@run_command
async def ping(
    run: AsyncMobilerun,
    serial: str | None,
    device_option: str | None,
    tcp: bool | None,
    config: str | None,
    debug: bool | None,
) -> None:
    """Ping a device to check if it is ready and accessible."""
    serial = serial_or_option(serial, device_option)
    settings = ConfigLoader.load(config).device
    serial = serial or settings.serial
    if not serial:
        raise click.UsageError("Pass DEVICE or --device.")
    kind = classify_target(serial)
    if kind == "cloud":
        raise click.ClickException(
            "device ping currently supports Android targets only."
        )
    http = kind == "http"
    token = settings.resolve_auth_token("android") if http else None
    if http and not token:
        raise click.ClickException(
            "Android Portal HTTP needs the Portal auth token. Set "
            "MOBILERUN_DEVICE_TOKEN or device.auth_token."
        )
    target = display_label(serial)
    try:
        if http:
            status = await run.local_setup.ping_portal(url=serial, token=token)
        else:
            status = await run.local_setup.ping_portal(
                serial, tcp=settings.use_tcp if tcp is None else tcp
            )
    except PortalUnavailable:
        reason = "Portal HTTP is not reachable." if http else "device not found"
        raise click.ClickException(f"{target}: {reason}") from None
    except (PortalError, LocalValidationError):
        raise click.ClickException(f"{target}: Portal check failed.") from None
    except Exception as exc:
        render_error(exc, debug=bool(debug))
        raise click.exceptions.Exit(1) from exc

    label = "Portal HTTP" if status.transport == "http" else "Portal"
    if not status.reachable:
        raise click.ClickException(f"{label} is not reachable.")
    if status.transport == "http":
        render.success("Portal HTTP is reachable.")
    else:
        render.success(f"{target}: Portal is accessible.")
