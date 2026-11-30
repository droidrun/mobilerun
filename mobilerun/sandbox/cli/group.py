"""Sandbox commands."""

import click

from mobilerun.cli.base.menu import MenuGroup
from mobilerun.utils.paths import local_store_path

from .activation import disable_command, enable_command
from .deploy import deploy_command
from .fire import fire_command
from .list import list_command
from .runs import runs_command


@click.group(cls=MenuGroup)
def sandbox() -> None:
    """Deploy and run cloud functions."""


@sandbox.command("path")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
def path(as_json: bool) -> None:
    """Show the local sandbox directory."""
    from mobilerun.sandbox.settings import get_sandbox_settings

    settings = get_sandbox_settings()
    info = local_store_path(
        settings.sandbox_directory,
        overridden=settings.MOBILERUN_SANDBOX_DIRECTORY is not None,
    )
    click.echo(info.format(as_json))


for command in (
    deploy_command,
    list_command,
    fire_command,
    runs_command,
    enable_command,
    disable_command,
):
    sandbox.add_command(command)
