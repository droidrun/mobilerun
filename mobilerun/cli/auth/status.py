"""Cloud login status command."""

import json
from dataclasses import asdict

import click
from mobilerun_core import AsyncMobilerun
from mobilerun_core.models.workspace_info import WorkspaceInfo
from rich.text import Text

from mobilerun.cli.base import render
from mobilerun.cli.base.run import coro
from mobilerun.clients.cloud.transport.device_flow import DeviceAuthorization
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings
from mobilerun.errors.base import MobilerunError
from mobilerun.models.credentials import SavedLogin


def workspace_rows(info: WorkspaceInfo) -> list[tuple[str, str]]:
    """Render only identity fields returned by the cloud endpoint."""
    rows = [("Workspace owner ID", info.owner_id), ("User ID", info.user_id)]
    if info.api_key_id:
        rows.append(("API key ID", info.api_key_id))
    return rows


@click.command(name="whoami", short_help="Show the current cloud account")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def whoami(as_json: bool) -> None:
    """Show the currently logged-in Mobilerun cloud user."""
    settings = get_settings()
    api_key = settings.MOBILERUN_API_KEY
    source = "environment" if api_key else "saved"
    creds: SavedLogin = {}
    if not api_key:
        creds = LoginStore.from_settings().load() or {}
        api_key = creds.get("api_key")
    if api_key:
        async with AsyncMobilerun() as run:
            workspace = await run.workspace.info()
        hint = f"…{api_key.get_secret_value()[-4:]}" if len(api_key) >= 8 else None
        if as_json:
            payload = {"source": source, "workspace": asdict(workspace)}
            if hint is not None:
                payload["api_key_hint"] = hint
            click.echo(json.dumps(payload))
            return
        render.message(f"API key login ({source})" + (f" {hint}" if hint else ""))
        render.kv(workspace_rows(workspace))
        return
    token = creds.get("access_token")
    auth_url = creds.get("auth_url") or settings.MOBILERUN_AUTH_URL
    if not token:
        raise click.ClickException("Not logged in (run `mobilerun account login`).")
    try:
        info = await DeviceAuthorization(auth_url).fetch_session(token)
    except MobilerunError as e:
        raise click.ClickException(f"session check failed: {e}") from e
    if info is None:
        raise click.ClickException(
            "Session not recognized (run `mobilerun account login` again)."
        )
    user = info.get("user", {})
    async with AsyncMobilerun() as run:
        workspace = await run.workspace.info()
    if as_json:
        click.echo(
            json.dumps(
                {
                    "source": "session",
                    "account": user.get("email", "?"),
                    "user_id": user.get("id", "?"),
                    "workspace": asdict(workspace),
                }
            )
        )
        return
    render.kv(
        [
            ("Account", user.get("email", "?")),
            ("User ID", Text(user.get("id", "?"), style="dim")),
        ]
        + [
            (label, value)
            for label, value in workspace_rows(workspace)
            if label != "User ID"
        ]
    )
