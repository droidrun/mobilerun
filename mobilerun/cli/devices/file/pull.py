import asyncio
import posixpath
from pathlib import Path

import click
from mobilerun_core import Device

from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("pull")
@click.argument("remote", required=False)
@click.argument("local", required=False, default=".", type=click.Path(path_type=Path))
@device_command
async def pull(remote: str | None, local: Path, device: Device) -> None:
    """Pull a file from a device."""
    remote = await require_text(remote, "remote")
    click.echo(f"Pulling from {display_label(device.id)}…", err=True)
    try:
        data = await device.pull_file(remote)
    except Exception as exc:
        # Core 3.0 can pass the ADB sync error through unchanged.
        if (
            type(exc).__module__ == "async_adbutils.errors"
            and type(exc).__name__ == "AdbError"
            and exc.args
            and exc.args[0] == "open failed: No such file or directory"
        ):
            raise click.ClickException(
                f"File {remote!r} does not exist on the phone."
            ) from exc
        raise
    destination = local / posixpath.basename(remote) if local.is_dir() else local
    await asyncio.to_thread(destination.write_bytes, data)
    click.echo(destination)
