"""Device target routing and ADB network address rules."""

import re
from typing import Literal
from uuid import UUID

import click
from click.core import ParameterSource

from mobilerun.config.settings import ADB_ADDRESS_PATTERN, ADB_PORT_PATTERN


def classify_target(target: str) -> Literal["http", "android", "cloud"]:
    """Distinguish HTTP endpoints, cloud UUIDs and Android serials."""
    if target.lower().startswith(("http://", "https://")):
        return "http"
    try:
        UUID(target)
    except ValueError:
        return "android"
    return "cloud"


def adb_tcp_address(target: str, *, default_port: int | None = None) -> str | None:
    """Return a host:port address, allowing a bare host only with a default port."""
    if re.fullmatch(ADB_ADDRESS_PATTERN + ADB_PORT_PATTERN, target):
        return target
    if default_port is not None and re.fullmatch(ADB_ADDRESS_PATTERN, target):
        return f"{target}:{default_port}"
    return None


def serial_or_option(serial: str | None, device_option: str | None) -> str | None:
    """Prefer an explicit option over an environment serial, but reject conflicting arguments."""
    if (
        device_option
        and serial != device_option
        and click.get_current_context().get_parameter_source("serial")
        is ParameterSource.COMMANDLINE
    ):
        raise click.UsageError(
            "DEVICE and --device refer to different devices; choose one."
        )
    return device_option or serial
