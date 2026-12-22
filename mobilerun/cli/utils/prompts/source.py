"""Shared source selection for device transfer commands."""

from collections.abc import Callable
from functools import wraps
from typing import Any

import click
from mobilerun_core import AsyncMobilerun

from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import (
    select_prompt_async,
    text_prompt_async,
)
from mobilerun.models.cli import SelectChoice


def source_arguments(
    path: str, reference: str
) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Validate the explicit source before a device command opens its connection."""

    def decorate(command: Callable[..., None]) -> Callable[..., None]:
        @wraps(command)
        def invoke(**kwargs: Any) -> None:
            local, resource_id = kwargs[path], kwargs[reference]
            if (
                reference == "app_id"
                and resource_id
                and (kwargs.get("device_android") or kwargs.get("device_ios"))
            ):
                raise click.UsageError(
                    "Workspace app IDs require a cloud device. Pass a local APK path instead of --app-id."
                )
            if local and resource_id:
                raise click.UsageError(
                    "Pass either a local path or a workspace ID, not both."
                )
            if not local and not resource_id and not is_interactive():
                raise click.UsageError("Provide a local path or a workspace ID.")
            command(**kwargs)

        return invoke

    return decorate


async def select_source_async(
    local: str | None,
    resource_id: str | None,
    *,
    apps: bool,
    run: AsyncMobilerun,
) -> tuple[str | None, str | None]:
    """Prompt for a missing source after explicit arguments have been validated."""
    if not local and not resource_id:
        choice = await select_prompt_async(
            "Choose a source",
            [
                SelectChoice("local", "Local file"),
                SelectChoice("workspace", "Workspace"),
            ],
        )
        if choice == "local":
            local = (await text_prompt_async("Local path")).strip()
            if local:
                local = str(
                    click.Path(exists=True, dir_okay=False).convert(local, None, None)
                )
        elif choice == "workspace":
            if apps:
                choices = [
                    SelectChoice(
                        item.resource_id,
                        item.name or item.identity.app_id,
                        item.resource_id,
                    )
                    for item in await run.workspace.list_apps()
                ]
            else:
                choices = [
                    SelectChoice(item.file_id, item.filename, item.file_id)
                    for item in await run.workspace.list_files()
                ]
            if not choices:
                raise click.ClickException("No workspace items found.")
            resource_id = await select_prompt_async("Select a workspace item", choices)
        else:
            raise click.Abort()
    if not local and not resource_id:
        raise click.UsageError("Provide a local path or a workspace ID.")
    return local, resource_id
