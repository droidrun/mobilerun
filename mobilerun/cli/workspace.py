"""Workspace CLI command groups."""

import asyncio
import copy
import json
from dataclasses import asdict

import click
from mobilerun_core import AsyncMobilerun

from mobilerun.cli.auth.status import workspace_rows
from mobilerun.cli.base import render
from mobilerun.cli.base.billing import paid
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument
from mobilerun.cli.base.run import coro
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.models.billing import Billing
from mobilerun.models.cli import SelectChoice


def file_choices(ctx: click.Context) -> list[SelectChoice]:
    async def choices() -> list[SelectChoice]:
        async with AsyncMobilerun() as run:
            items = await run.workspace.list_files()
        return [
            SelectChoice(item.file_id, item.filename, item.file_id) for item in items
        ]

    return asyncio.run(choices())


def app_choices(ctx: click.Context) -> list[SelectChoice]:
    async def choices() -> list[SelectChoice]:
        async with AsyncMobilerun() as run:
            items = await run.workspace.list_apps()
        return [
            SelectChoice(
                item.resource_id, item.name or item.identity.app_id, item.resource_id
            )
            for item in items
        ]

    return asyncio.run(choices())


@click.group(cls=MenuGroup)
def workspace() -> None:
    """Manage workspace files and apps."""


@workspace.command("current")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def current(as_json: bool) -> None:
    """Show which workspace (account) the current login uses."""
    try:
        async with AsyncMobilerun() as run:
            info = await run.workspace.info()
    except RuntimeError:
        if LoginStore.from_settings().resolve_api_key():
            raise
        raise click.ClickException(
            "Not logged in (run `mobilerun account login`)."
        ) from None
    if as_json:
        click.echo(json.dumps(asdict(info)))
    else:
        render.kv(workspace_rows(info))


@workspace.group(cls=MenuGroup)
def files() -> None:
    """Manage workspace files."""


@paid(Billing("workspace storage"))
@files.command("upload")
@click.argument(
    "paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False)
)
@coro
async def upload_files(paths: tuple[str, ...], as_json: bool) -> None:
    """Upload local files to the workspace."""
    entries = []
    async with AsyncMobilerun() as run:
        for path in paths:
            click.echo(f"Uploading {path}…", err=True)
            try:
                item = await run.workspace.upload_file(path)
            except (click.Abort, click.exceptions.Exit):
                raise
            except Exception as exc:
                if not as_json:
                    raise
                entries.append(
                    {"path": path, "status": "failed", "error": safe_error_message(exc)}
                )
                continue
            entries.append(
                {"id": item.file_id, "status": "uploaded", "name": item.filename}
            )
            if not as_json:
                render.success(f"Uploaded {item.filename}")
                render.kv([("File ID", render.secondary(item.file_id))])
    if as_json:
        click.echo(json.dumps(entries))
        if any(entry["status"] == "failed" for entry in entries):
            click.get_current_context().exit(1)


@files.command("list")
@click.option("--json", "as_json", is_flag=True)
@coro
async def list_files(as_json: bool) -> None:
    """List workspace files."""
    async with AsyncMobilerun() as run:
        items = await run.workspace.list_files()
    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "id": item.file_id,
                        "name": item.filename,
                        "mime_type": item.mime_type,
                        "size_bytes": item.size_bytes,
                        "created_at": item.created_at,
                    }
                    for item in items
                ],
                default=str,
            )
        )
    else:
        if not items:
            render.empty("files", "Upload one: mobilerun workspace files upload")
            return
        render.heading(len(items), "file")
        render.table(
            [
                [item.filename, str(item.size_bytes), render.secondary(item.file_id)]
                for item in items
            ]
        )


@files.command("download")
@click.option("--json", "as_json", is_flag=True)
@click.argument("file_id", cls=PromptingArgument, choices=file_choices)
@click.argument("dest", required=False, default=".")
@coro
async def download_file(file_id: str, dest: str, as_json: bool) -> None:
    """Download a workspace file."""
    click.echo(f"Downloading {file_id}…", err=True)
    async with AsyncMobilerun() as run:
        path = await run.workspace.download_file(file_id, dest)
    click.echo(
        json.dumps({"id": file_id, "status": "downloaded", "path": str(path)})
        if as_json
        else path
    )


@files.command("rm")
@click.option("--json", "as_json", is_flag=True)
@click.argument(
    "file_id", cls=PromptingArgument, choices=file_choices, nargs=-1, required=True
)
@click.option("--yes", "-y", is_flag=True)
@coro
async def delete_file(file_id: tuple[str, ...], yes: bool, as_json: bool) -> None:
    """Delete workspace files."""

    async with AsyncMobilerun() as run:

        async def remove(item_id: str) -> str:
            await run.workspace.delete_file(item_id)
            return "deleted"

        await cleanup(
            file_id,
            action="Delete",
            noun="workspace file",
            yes=yes,
            as_json=as_json,
            operation=remove,
        )


_remove_file = copy.copy(delete_file)
_remove_file.name = "remove"
_remove_file.hidden = True
files.add_command(_remove_file)


@workspace.group(
    cls=MenuGroup,
    epilog="Tip: add more apps, including from the Mobilerun App Store, in the dashboard: https://cloud.mobilerun.ai/apps",
)
def apps() -> None:
    """Manage the workspace app library."""


@apps.command("list")
@click.option("--json", "as_json", is_flag=True)
@coro
async def list_apps(as_json: bool) -> None:
    """List workspace apps."""
    async with AsyncMobilerun() as run:
        items = await run.workspace.list_apps()
    if as_json:
        click.echo(
            json.dumps(
                [
                    {
                        "id": item.resource_id,
                        "name": item.name,
                        "package": item.identity.app_id,
                        "version": item.identity.version_name or "",
                        "version_code": item.identity.version_code,
                        "path": None,
                    }
                    for item in items
                ],
                default=str,
            )
        )
    else:
        if not items:
            render.empty(
                "apps",
                "Upload one: mobilerun workspace apps upload, or add from the App Store: https://cloud.mobilerun.ai/apps",
            )
            return
        render.heading(len(items), "app")
        render.table(
            [
                [
                    item.name or item.identity.app_id,
                    render.secondary(item.identity.app_id if item.name else ""),
                    render.secondary(item.resource_id),
                ]
                for item in items
            ]
        )


@paid(Billing("workspace storage"))
@apps.command("upload")
@click.argument(
    "apk", cls=PromptingArgument, type=click.Path(exists=True, dir_okay=False)
)
@coro
async def upload_app(apk: str, as_json: bool) -> None:
    """Upload an APK to the workspace."""
    click.echo(f"Uploading {apk}…", err=True)
    async with AsyncMobilerun() as run:
        item = await run.workspace.upload_app(apk)
    if as_json:
        click.echo(
            json.dumps(
                {
                    "id": item.resource_id,
                    "status": "uploaded",
                    "name": item.name,
                    "package": item.identity.app_id,
                }
            )
        )
    else:
        render.success(f"Uploaded {item.name or item.identity.app_id}")
        render.kv(
            [
                ("Package", item.identity.app_id),
                ("App ID", render.secondary(item.resource_id)),
            ]
        )


@apps.command("remove")
@click.option("--json", "as_json", is_flag=True)
@click.argument(
    "app_id", cls=PromptingArgument, choices=app_choices, nargs=-1, required=True
)
@click.option("--yes", "-y", is_flag=True)
@coro
async def delete_app(app_id: tuple[str, ...], yes: bool, as_json: bool) -> None:
    """Delete apps from the workspace."""

    async with AsyncMobilerun() as run:

        async def remove(item_id: str) -> str:
            await run.workspace.delete_app(item_id)
            return "deleted"

        await cleanup(
            app_id,
            action="Delete",
            noun="workspace app",
            yes=yes,
            as_json=as_json,
            operation=remove,
        )
