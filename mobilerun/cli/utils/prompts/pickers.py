"""Device-scoped choices, fetched only after opening the selected device."""

import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import (
    select_prompt_async,
    text_prompt_async,
)
from mobilerun.models.cli import SelectChoice


async def choose_value_async(
    value: str | None, label: str, choices: list[SelectChoice]
) -> str:
    if value is not None:
        return value
    if not is_interactive():
        raise click.UsageError(f"Missing argument '{label.upper()}'.")
    selected = await select_prompt_async(
        label, [*choices, SelectChoice("__manual__", "Enter manually…")]
    )
    if selected is None:
        raise click.exceptions.Exit(0)
    return await text_prompt_async(label) if selected == "__manual__" else selected


async def choose_app(device: AsyncDevice, package: str | None) -> str:
    if package is not None or not is_interactive():
        return await choose_value_async(package, "package", [])
    try:
        apps = await device.list_apps()
    except Exception:
        click.echo("Could not load installed apps; enter a package manually.", err=True)
        return await choose_value_async(None, "package", [])
    choices = [
        SelectChoice(app.identity.app_id, app.name, app.identity.app_id) for app in apps
    ]
    return await choose_value_async(None, "package", choices)


async def require_text(value: str | None, label: str) -> str:
    """Prompt for omitted required text after the command selects a device."""
    if value is not None:
        return value
    if not is_interactive():
        raise click.UsageError(f"Missing argument '{label.upper()}'.")
    value = (await text_prompt_async(label)).strip()
    if not value:
        raise click.exceptions.Exit(0)
    return value
