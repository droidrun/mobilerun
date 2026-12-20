"""Discover existing local and cloud devices without creating resources."""

import logging
from contextlib import nullcontext

import click
from mobilerun_core import CloudLifecycleError, DeviceInfo, LocalDevices
from mobilerun_core.domains import CloudDevices

from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.devices.base.selection import open_client
from mobilerun.cli.devices.utils.connection.adb import adb_missing, adb_missing_message
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.errors.base import CredentialError
from mobilerun.errors.cloud import CloudAuthRequired

logger = logging.getLogger(__name__)


async def discover_devices(
    *,
    local: bool = True,
    cloud: bool = True,
    base_url: str | None = None,
    strict: bool = False,
    run: AsyncMobilerun | None = None,
) -> list[DeviceInfo]:
    """Fetch descriptors without dialing devices; strict mode raises cloud errors."""
    devices: list[DeviceInfo] = []
    if local:
        try:
            async for device in LocalDevices().list():
                item = device.info()
                if item.backend != "local-android-adb" or (
                    "://" not in item.id and not item.id.startswith("//")
                ):
                    devices.append(item)
        except ValueError:
            click.echo("Local inventory unavailable: invalid device route.", err=True)
        except Exception as exc:
            if adb_missing():
                reason = adb_missing_message()
            else:
                reason = f"Local inventory unavailable: {safe_error_message(exc)}"
            click.echo(reason, err=True)
            logger.debug("Local inventory discovery failed", exc_info=True)
    if not cloud:
        return devices
    try:
        async with (
            nullcontext(run)
            if run is not None
            else open_client(base_url=base_url, cloud=True)
        ) as owner:
            assert owner is not None
            devices.extend(
                [device.info() async for device in CloudDevices(client=owner).list()]
            )
    except CloudAuthRequired as exc:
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
