"""Cloud device logout command."""

import click

from mobilerun.cli.base import render
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings


@click.command()
def logout() -> None:
    """Remove the saved Mobilerun cloud login."""
    if LoginStore.from_settings().clear():
        render.success("Logged out.")
    else:
        render.warn("Not logged in.")
    if get_settings().MOBILERUN_API_KEY:
        render.warn("MOBILERUN_API_KEY is still set and overrides saved credentials.")
