"""Create and retain a cloud phone."""

import asyncio
import json
import math
import re
import sys
from contextlib import redirect_stdout
from typing import Any, get_args, get_type_hints
from uuid import uuid4

import click
import httpx
from mobilerun_core import CloudLifecycleError, DeviceInfo
from mobilerun_sdk import APIError, AsyncMobilerun
from mobilerun_sdk.types.device_create_params import DeviceCreateParams

from mobilerun.cli.base import choices, render
from mobilerun.cli.base.checkout import complete_checkout
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.prompts import select_prompt_async
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.utils.approval import AsyncHitlGate, cli_hitl_gate
from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper

OPERATION = "create_cloud"
ERROR_KEY = f"AsyncMobilerun.{OPERATION}"
CREATE_DRAIN_SECONDS = 30.0
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
COUNTRY_PATTERN = re.compile(r"[A-Za-z]{2}")


def _blank(value: str | None) -> bool:
    return value is not None and not value.strip()


def _check_options(
    *,
    name: str | None,
    country: str | None,
    locale: str | None,
    timezone: str | None,
    template: str | None,
    apps: tuple[str, ...],
    android_version: int | None,
    ready_timeout: float,
) -> None:
    """Reject invalid input before anything is approved, prompted or paid."""
    texts = {
        "--name": name,
        "--country": country,
        "--locale": locale,
        "--timezone": timezone,
        "--template": template,
    }
    for option, value in texts.items():
        if _blank(value):
            raise click.UsageError(f"{option} must not be empty.")
    if country is not None and not COUNTRY_PATTERN.fullmatch(country):
        raise click.UsageError("--country must be a two-letter country code.")
    if any(not app.strip() for app in apps):
        raise click.UsageError("--app must not be empty.")
    if template is not None and (apps or android_version is not None):
        raise click.UsageError(
            "--template cannot be combined with --app or --android-version."
        )
    if not math.isfinite(ready_timeout):
        raise click.UsageError("--ready-timeout must be a finite number.")


async def _drain_create(create: "asyncio.Task[Any]", request_key: str) -> str:
    """Describe the outcome of a create that was cancelled after dispatch."""
    await asyncio.wait({create}, timeout=CREATE_DRAIN_SECONDS)
    if create.done() and not create.cancelled() and create.exception() is None:
        return f"Cloud create was interrupted; device {create.result().id} was created and kept"
    return _recovery_note(None, request_key)


def _verified(ready: Any, device_id: str) -> DeviceInfo:
    descriptor = DeviceInfo.from_cloud_sdk(ready, OPERATION)
    if descriptor.id != device_id:
        raise CloudLifecycleError(OPERATION, "server returned a different device ID")
    if not descriptor.ready:
        raise CloudLifecycleError(
            OPERATION, "server did not report the device as ready"
        )
    return descriptor


async def _create_phone(
    client: AsyncMobilerun,
    params: dict[str, Any],
    ready_timeout: float,
    approve: AsyncHitlGate,
) -> DeviceInfo:
    """Ask for approval, create one phone, keep it, and wait until it is ready."""
    await approve("device.create_cloud", {})
    # A paid write is never retried by the SDK; one key covers the whole command.
    request_key = str(uuid4())
    create = asyncio.create_task(
        client.with_options(max_retries=0).devices.create(
            **params, idempotency_key=request_key
        )
    )
    device_id: str | None = None
    try:
        # Shielded: a cancel must not drop an accepted create, so its id stays known.
        created = await asyncio.shield(create)
        device_id = created.id
        # Both bounds are needed: the outer one limits the whole wait, the inner one
        # lifts the SDK's 60 s default for this single long-polling request.
        async with asyncio.timeout(ready_timeout):
            ready = await client.devices.wait_ready(device_id, timeout=ready_timeout)
        return _verified(ready, device_id)
    except (APIError, httpx.HTTPError) as exc:
        failure = CloudErrorMapper.from_exception(exc, ERROR_KEY)
        failure.add_note(_recovery_note(device_id, request_key))
        raise failure from None
    except CloudLifecycleError as exc:
        exc.add_note(_recovery_note(device_id, request_key))
        raise
    except (TimeoutError, asyncio.CancelledError) as exc:
        if device_id is None:
            exc.add_note(await _drain_create(create, request_key))
        else:
            exc.add_note(_recovery_note(device_id, request_key))
        raise


def _recovery_note(device_id: str | None, request_key: str) -> str:
    if device_id is None:
        return f"Cloud create outcome unknown; request key {request_key}"
    return f"Cloud creation kept device {device_id}"


@click.command(short_help="Create a cloud phone.")
@click.option("--name", help="Name for the new phone.")
@click.option(
    "--plan", type=click.Choice(get_args(get_type_hints(DeviceCreateParams)["billing"]))
)
@click.option(
    "--device-type",
    type=click.Choice(get_args(get_type_hints(DeviceCreateParams)["device_type"])),
)
@click.option("--country", help="Two-letter country code.")
@click.option("--locale")
@click.option("--timezone")
@click.option("--android-version", type=click.IntRange(min=1))
@click.option("--app", "apps", multiple=True, help="App reference; repeat as needed.")
@click.option("--template")
@click.option("--proxy", help="Required Connect proxy ID.")
@click.option(
    "--ready-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=300.0,
    show_default=True,
)
@click.option("--json", "as_json", is_flag=True)
@click.option("--base-url", help="Cloud API base URL")
@click.option(
    "--yes", "-y", is_flag=True, help="Approve this command without prompting."
)
@coro
async def create(
    base_url: str | None,
    yes: bool,
    name: str | None,
    plan: str | None,
    device_type: str | None,
    country: str | None,
    locale: str | None,
    timezone: str | None,
    android_version: int | None,
    apps: tuple[str, ...],
    template: str | None,
    proxy: str | None,
    ready_timeout: float,
    as_json: bool,
) -> None:
    """Create a new cloud phone (included phone credits first; then prepaid credits and permitted overage)."""
    _check_options(
        name=name,
        country=country,
        locale=locale,
        timezone=timezone,
        template=template,
        apps=apps,
        android_version=android_version,
        ready_timeout=ready_timeout,
    )
    if not proxy:
        if not is_interactive():
            raise click.UsageError("Missing required option '--proxy'.")
        ctx = click.get_current_context()
        proxy_choices = await asyncio.to_thread(choices.proxies, ctx, usable_only=True)
        if not proxy_choices:
            raise click.ClickException(
                "No Connect proxy found. Create one first: mobilerun proxy create --country de"
            )
        with redirect_stdout(sys.stderr):
            proxy = await select_prompt_async("Connect proxy", proxy_choices)
        if not proxy:
            raise click.exceptions.Exit(0)
    if not ID_PATTERN.fullmatch(proxy):
        raise click.UsageError("--proxy must be a Connect proxy ID.")
    params: dict[str, Any] = {"proxy": {"connect": {"id": proxy}}}
    optional = {
        "device_type": device_type,
        "name": name,
        "body_country": country,
        "locale": locale,
        "timezone": timezone,
        "android_version": android_version,
        "apps": list(apps) or None,
        "template": template,
        "billing": plan,
    }
    params.update({key: value for key, value in optional.items() if value is not None})
    async with cloud_client(base_url=base_url) as client:
        phone = await complete_checkout(
            _create_phone(client, params, ready_timeout, cli_hitl_gate(yes=yes))
        )
    if as_json:
        click.echo(
            json.dumps({"id": phone.id, "name": phone.name, "state": phone.state})
        )
    else:
        render.success(
            f"Created {phone.id} ({phone.name or 'unnamed'}, {phone.state or 'unknown'})"
        )
