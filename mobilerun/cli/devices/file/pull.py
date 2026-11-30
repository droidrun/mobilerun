import asyncio
import posixpath
from pathlib import Path

import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.prompts.pickers import require_text


@click.command("pull")
@click.argument("remote", required=False)
@click.argument("local", required=False, default=".", type=click.Path(path_type=Path))
@device_command
async def pull(remote: str | None, local: Path, device: AsyncDevice) -> None:
    """Pull a file from a device."""
    remote = await require_text(remote, "remote")
    click.echo(f"Pulling from {display_label(device.device_id)}…", err=True)
    data = await device.pull_file(remote)
    destination = local / posixpath.basename(remote) if local.is_dir() else local
    await asyncio.to_thread(destination.write_bytes, data)
    click.echo(destination)
