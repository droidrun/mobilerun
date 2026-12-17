"""Common interfaces shared by the Mobilerun framework."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mobilerun.core.credentials import CloudCredentials
    from mobilerun.core.mailbox import CloudMailbox
    from mobilerun.core.phone_number import CloudPhoneNumber
    from mobilerun.core.proxy import (
        CloudFixedProxy,
        CloudRotatingProxy,
        CloudSocks5Proxy,
    )
    from mobilerun.core.workspace import Workspace

__all__ = [
    "Workspace",
    "CloudCredentials",
    "CloudMailbox",
    "CloudPhoneNumber",
    "CloudFixedProxy",
    "CloudRotatingProxy",
    "CloudSocks5Proxy",
]


_EXPORT_MODULES = {
    "Workspace": "mobilerun.core.workspace",
    "CloudCredentials": "mobilerun.core.credentials",
    "CloudMailbox": "mobilerun.core.mailbox",
    "CloudPhoneNumber": "mobilerun.core.phone_number",
    "CloudFixedProxy": "mobilerun.core.proxy",
    "CloudRotatingProxy": "mobilerun.core.proxy",
    "CloudSocks5Proxy": "mobilerun.core.proxy",
}


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MODULES:
        return getattr(import_module(_EXPORT_MODULES[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
