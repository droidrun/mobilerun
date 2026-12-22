"""Choose a default device, optionally connecting an ADB network address."""

import click
from mobilerun_core import LocalSetup

from mobilerun.cli.base import render
from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.base.prompts import select_prompt_async as select_prompt
from mobilerun.cli.base.prompts import text_prompt_async as text_prompt
from mobilerun.cli.devices.base.device import run_command
from mobilerun.cli.devices.utils.approval import Approve
from mobilerun.cli.devices.utils.connection.default import save_default_device
from mobilerun.cli.devices.utils.connection.discovery import discover_devices
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.targets import adb_tcp_address, classify_target


@click.command(
    name="set-default", short_help="Set the default device; connect network addresses."
)
@click.argument("target", required=False)
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False))
@run_command
async def connect(
    target: str | None,
    config_path: str | None,
    local: LocalSetup,
    base_url: str | None,
    approve: Approve,
) -> None:
    """Choose the device Mobilerun uses by default (picker, ID, or host:port for network devices)."""
    if target is None and not is_interactive():
        raise click.ClickException("Pass a device id or host:port.")
    devices = await discover_devices(base_url=base_url)
    if target is None:
        choices = [
            SelectChoice(
                device.id,
                display_label(device.id)
                + (f" ({device.name})" if device.name else "")
                + (f" [{device.state}]" if device.state else "")
                + (" cloud" if device.backend == "cloud" else " local")
                + (" (not ready)" if not device.ready else ""),
            )
            for device in devices
        ]
        choices.append(
            SelectChoice("__add_address__", "Add device by address (host:port)…")
        )
        try:
            target = await select_prompt("Select a device", choices)
            if target is None:
                click.get_current_context().exit(0)
            if target == "__add_address__":
                target = await text_prompt("Device address (host[:port])")
        except (KeyboardInterrupt, click.Abort, EOFError):
            click.get_current_context().exit(130)
    if not any(device.id == target for device in devices):
        address = adb_tcp_address(target, default_port=5555)
        if address is None or classify_target(target) == "cloud":
            raise click.ClickException(
                f"Device {display_label(target)} is not available."
            )
        await approve("local.connect_android", {})
        try:
            result = await local.connect_android(address)
        except Exception as exc:
            raise click.ClickException(
                f"Failed to connect to {target}: {safe_error_message(exc)}"
            ) from exc
        if not result.success:
            raise click.ClickException(f"Failed to connect to {target}")
        target = result.facts.get("transport_serial", result.serial)
    save_default_device(target, config_path=config_path)
    render.success(f"Connected {display_label(target)} (default device)")
