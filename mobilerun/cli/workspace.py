"""Workspace CLI command groups."""

import asyncio
import copy
import json
from dataclasses import asdict

import click

from mobilerun.cli.auth.status import workspace_rows
from mobilerun.cli.base import render
from mobilerun.cli.base.cleanup import cleanup
from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.base.menu import MenuGroup, PromptingArgument
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import STORAGE_BILLING, confirm_paid_action
from mobilerun.core.workspace import Workspace
from mobilerun.errors.cloud import CloudAuthRequired


def file_choices(ctx: click.Context) -> list[SelectChoice]:
    return [
        SelectChoice(item.id, item.name, item.id)
        for item in asyncio.run(Workspace().list_files())
    ]


def app_choices(ctx: click.Context) -> list[SelectChoice]:
    return [
        SelectChoice(
            item.resource_id, item.name or item.identity.app_id, item.resource_id
        )
        for item in asyncio.run(Workspace().list_apps())
    ]


@click.group(cls=MenuGroup)
def workspace() -> None:
    """Manage workspace files and apps."""


@workspace.command("current")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def current(as_json: bool) -> None:
    """Show which workspace (account) the current login uses."""
    try:
        info = await Workspace().info()
    except CloudAuthRequired:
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


@files.command("upload")
@click.option("--json", "as_json", is_flag=True)
@click.option("--yes", "-y", is_flag=True, help="Approve without prompting.")
@click.argument(
    "paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False)
)
@coro
async def upload_files(paths: tuple[str, ...], as_json: bool, yes: bool) -> None:
    """Upload local files to the workspace."""
    await confirm_paid_action(
        "Upload workspace files",
        yes=yes,
        billing=STORAGE_BILLING,
    )
    entries = []
    for path in paths:
        click.echo(f"Uploading {path}…", err=True)
        try:
            item = await Workspace().upload_file(path)
        except (click.Abort, click.exceptions.Exit):
            raise
        except Exception as exc:
            if not as_json:
                raise
            entries.append(
                {"path": path, "status": "failed", "error": safe_error_message(exc)}
            )
            continue
        entries.append({"id": item.id, "status": "uploaded", "name": item.name})
        if not as_json:
            render.success(f"Uploaded {item.name}")
            render.kv([("File ID", render.secondary(item.id))])
    if as_json:
        click.echo(json.dumps(entries))
        if any(entry["status"] == "failed" for entry in entries):
            click.get_current_context().exit(1)


@files.command("list")
@click.option("--json", "as_json", is_flag=True)
@coro
async def list_files(as_json: bool) -> None:
    """List workspace files."""
    items = await Workspace().list_files()
    if as_json:
        click.echo(json.dumps([asdict(item) for item in items], default=str))
    else:
        if not items:
            render.empty("files", "Upload one: mobilerun workspace files upload")
            return
        render.heading(len(items), "file")
        render.table(
            [
                [item.name, str(item.size_bytes), render.secondary(item.id)]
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
    path = await Workspace().download_file(file_id, dest)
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

    async def remove(item_id: str) -> str:
        await Workspace().delete_file(item_id)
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
    items = await Workspace().list_apps()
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
                        "path": item.path,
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


@apps.command("upload")
@click.option("--json", "as_json", is_flag=True)
@click.option("--yes", "-y", is_flag=True, help="Approve without prompting.")
@click.argument(
    "apk", cls=PromptingArgument, type=click.Path(exists=True, dir_okay=False)
)
@coro
async def upload_app(apk: str, as_json: bool, yes: bool) -> None:
    """Upload an APK to the workspace."""
    await confirm_paid_action(
        "Upload a workspace APK",
        yes=yes,
        billing=STORAGE_BILLING,
    )
    click.echo(f"Uploading {apk}…", err=True)
    item = await Workspace().upload_app(apk)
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

    async def remove(item_id: str) -> str:
        await Workspace().delete_app(item_id)
        return "deleted"

    await cleanup(
        app_id,
        action="Delete",
        noun="workspace app",
        yes=yes,
        as_json=as_json,
        operation=remove,
    )
