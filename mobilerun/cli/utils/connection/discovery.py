"""Discover existing local and cloud devices without creating resources."""

import logging
from collections.abc import Sequence
from contextlib import nullcontext

import click
from mobilerun_core import AsyncMobilerun, CloudLifecycleError, DeviceDescriptor
from mobilerun_core.errors import CloudCredentialsRequired
from mobilerun_sdk import APIError

from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.devices.base.selection import open_client
from mobilerun.cli.utils.connection.adb import adb_missing, adb_missing_message
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.errors.base import CredentialError

logger = logging.getLogger(__name__)


async def discover_devices(
    *,
    local: bool = True,
    cloud: bool = True,
    include_portal: bool = False,
    base_url: str | None = None,
    strict: bool = False,
    run: AsyncMobilerun | None = None,
) -> list[DeviceDescriptor]:
    """Fetch descriptors without dialing devices; strict mode raises cloud errors."""
    devices: list[DeviceDescriptor] = []
    inventory: Sequence[DeviceDescriptor]
    if local:
        try:
            async with (
                nullcontext(run)
                if run is not None
                else open_client(base_url=base_url, local_only=True)
            ) as owner:
                if include_portal:
                    # Core exposes configured Portal routes alongside ready ADB
                    # devices; raw ADB inventory includes offline transports.
                    handles = [
                        device async for device in owner.devices.list(scope="local")
                    ]
                    inventory = [handle.info() for handle in handles]
                else:
                    inventory = await owner.local.list_android_devices()
        except Exception as exc:
            if adb_missing():
                reason = adb_missing_message()
            else:
                reason = f"Local inventory unavailable: {safe_error_message(exc)}"
            click.echo(reason, err=True)
            logger.debug("Local inventory discovery failed", exc_info=True)
        else:
            devices.extend(
                item
                for item in inventory
                if item.backend != "local-android-adb"
                or ("://" not in item.id and not item.id.startswith("//"))
            )
    if not cloud:
        return devices
    try:
        if run is not None and not LoginStore.from_settings().resolve_api_key():
            raise CloudCredentialsRequired()
        async with (
            nullcontext(run)
            if run is not None
            else open_client(base_url=base_url, cloud=True)
        ) as owner:
            try:
                devices.extend(await owner.devices.list_cloud())
            except ValueError:
                # Preserve the CLI's actionable login diagnostic. Other ValueErrors
                # still go through the generic, redacted discovery error path.
                LoginStore.from_settings().load()
                raise
    except CloudCredentialsRequired as exc:
        if strict:
            raise click.ClickException(
                "No cloud API key found. Set MOBILERUN_API_KEY or run `mobilerun account login`."
            ) from exc
    except CredentialError as exc:
        if strict:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Warning: {exc}", err=True)
    except Exception as exc:
        if strict:
            if isinstance(exc, APIError):
                raise
            if not isinstance(exc, CloudLifecycleError):
                raise click.ClickException(
                    "Error listing cloud devices: offline or unavailable (use --debug for details)."
                ) from exc
            raise click.ClickException(
                f"Error listing cloud devices: {safe_error_message(exc)}"
            ) from exc
        reason = (
            safe_error_message(exc)
            if isinstance(exc, CloudLifecycleError)
            else "offline or unavailable"
        )
        click.echo(f"Warning: Error listing cloud devices: {reason}", err=True)
        logger.debug("Cloud discovery failed; returning available inventory.")
    return devices
