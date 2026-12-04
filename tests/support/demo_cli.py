"""CLI options and device error handling shared by standalone demos."""

import argparse
import asyncio
import sys
from collections.abc import Coroutine
from typing import Any

import click
from mobilerun_core import (
    AsyncMobilerun,
    CloudLifecycleError,
    DeviceDisconnectedError,
    PortalError,
)

from mobilerun.cli.base.errors import safe_error_message
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.devices.utils.connection.default import device_target
from mobilerun.cli.devices.utils.connection.device import pick_device
from mobilerun.cli.devices.utils.targets import classify_target
from mobilerun.config.loader import ConfigLoader
from mobilerun.errors.base import MobilerunError
from mobilerun.errors.cloud import BillingError

UNREACHABLE = (
    CloudLifecycleError,
    ConnectionError,
    DeviceDisconnectedError,
    PortalError,
)
_DEMO_ERRORS = (
    *UNREACHABLE,
    MobilerunError,
    click.ClickException,
    TimeoutError,
    ValueError,
)


def add_mode(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--live", action="store_true", help="Use real services or devices"
    )
    mode.add_argument(
        "--fake", action="store_true", help="Run the offline example (default)"
    )


def run_live(work: Coroutine[Any, Any, int | None]) -> int:
    try:
        return asyncio.run(work) or 0
    except* _DEMO_ERRORS as error:
        cause = error.exceptions[0]
        while isinstance(cause, BaseExceptionGroup):
            cause = cause.exceptions[0]
        if isinstance(cause, BillingError):
            message = safe_error_message(cause)
        elif isinstance(cause, (ValueError, TimeoutError, *UNREACHABLE)):
            message = (
                "Device or service is not reachable; check the target and connection."
            )
        else:
            message = safe_error_message(cause)
        print(f"Error: {message}", file=sys.stderr)
    return 1


async def choose_cloud(run: AsyncMobilerun, explicit: str | None) -> str:
    if explicit:
        return explicit
    saved, _ = device_target(None, ConfigLoader.load().device, "cloud")
    if saved and classify_target(saved) == "cloud":
        return saved
    if not is_interactive():
        raise click.ClickException(
            "Pass --cloud-device or save a cloud phone with `mobilerun device connect`."
        )
    return (await pick_device(run, "cloud")).device_id
