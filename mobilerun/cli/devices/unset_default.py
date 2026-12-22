"""Clear the default device or disconnect a specific ADB TCP device."""

import click
from mobilerun_core import LocalSetup

from mobilerun.cli.base import render
from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.devices.base.device import run_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.connection.default import save_default_device
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.targets import adb_tcp_address
from mobilerun.config.loader import ConfigLoader


@click.command(
    name="unset-default", short_help="Clear the default or disconnect a network device."
)
@click.argument("target", required=False)
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False))
@run_command
async def disconnect(
    target: str | None,
    config_path: str | None,
    local: LocalSetup,
    approve: Approve,
) -> None:
    """Clear the default, or disconnect a specific network device."""
    default = ConfigLoader.load(config_path).device.serial
    if target is None:
        if default is None:
            click.echo("No default device.")
            return
        target = default
    address = adb_tcp_address(target)
    label = display_label(target)
    if target != default and address is None:
        raise click.ClickException(f"{label} is not a TCP device address.")
    if address is not None:
        await approve("local.disconnect_android", {})
        try:
            result = await local.disconnect_android(address)
        except Exception as exc:
            raise click.ClickException(
                f"Failed to disconnect {label}: {safe_error_message(exc)}"
            ) from exc
        if not result.success:
            raise click.ClickException(f"Failed to disconnect {label}")
    if target == default:
        save_default_device(None, config_path=config_path)
    render.success(f"Disconnected {label}")
