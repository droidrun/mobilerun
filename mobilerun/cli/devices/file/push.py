import mimetypes
import posixpath
from pathlib import Path

import click
from mobilerun_core import AsyncDevice, AsyncMobilerun, UnsupportedOperation

from mobilerun.cli.devices.base.commands.source import SourceCommand
from mobilerun.cli.devices.base.device import device_command
from mobilerun.cli.utils.approval import confirm_device_action
from mobilerun.cli.utils.labels import display_label
from mobilerun.cli.utils.prompts.source import (
    select_source_async,
    source_arguments,
)
from mobilerun.config.settings import DOWNLOAD_DIR, MEDIA_DIR


@click.command("push", cls=SourceCommand)
@click.argument("path", required=False, type=click.Path(exists=True, dir_okay=False))
@click.option("--dest")
@click.option("--file-id", help="Push a workspace file by ID.")
@source_arguments("path", "file_id")
@device_command
async def push(
    path: str | None,
    file_id: str | None,
    dest: str | None,
    device: AsyncDevice,
    run: AsyncMobilerun,
) -> None:
    """Push a local or workspace file to a device."""
    if not device.supports("push_file"):
        raise UnsupportedOperation(
            verb="push_file",
            backend=device.info().backend or "unknown",
            reason="the connected device does not advertise file uploads",
        )
    path, file_id = await select_source_async(path, file_id, apps=False, run=run)
    item = None
    workspace = run.workspace
    if file_id:
        items = await workspace.list_files()
        item = next((item for item in items if item.file_id == file_id), None)
        if item is None:
            raise click.ClickException("Workspace file not found")
        name = Path(item.filename).name
    else:
        assert path is not None
        name = Path(path).name
    mime = mimetypes.guess_type(name)[0] or ""
    media = mime.startswith(("image/", "video/"))
    device_path = posixpath.join(dest or (MEDIA_DIR if media else DOWNLOAD_DIR), name)
    scan_media = media and device.info().backend == "local-android-adb"
    await confirm_device_action("push file to device")
    click.echo(f"Pushing to {display_label(device.device_id)}…", err=True)
    if item is not None:
        await workspace.push_file(item, device, device_path, scan_media=scan_media)
    else:
        assert path is not None
        await device.push_file(path, device_path, scan_media=scan_media)
    click.echo(device_path)
