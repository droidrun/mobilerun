"""Common interfaces shared by the Mobilerun framework."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mobilerun_core.domains import (
        Credential,
        Mailbox,
        PhoneNumber,
        PhoneNumbers,
        Proxies,
        Proxy,
        ResourceRef,
    )

    from mobilerun.core.operator.tasks import Tasks
    from mobilerun.core.proxy import (
        CloudFixedProxy,
        CloudRotatingProxy,
        CloudSocks5Proxy,
    )
    from mobilerun.core.workspace import Workspace

__all__ = [
    "CloudFixedProxy",
    "CloudRotatingProxy",
    "CloudSocks5Proxy",
    "Tasks",
    "Workspace",
    "PhoneNumber",
    "PhoneNumbers",
    "Proxy",
    "Proxies",
    "Mailbox",
    "Credential",
    "ResourceRef",
]

_EXPORT_MODULES = {
    "CloudFixedProxy": "mobilerun.core.proxy",
    "CloudRotatingProxy": "mobilerun.core.proxy",
    "CloudSocks5Proxy": "mobilerun.core.proxy",
    "Tasks": "mobilerun.core.operator.tasks",
    "Workspace": "mobilerun.core.workspace",
    # Core's domain types, re-exported so extension authors import from one place.
    "PhoneNumber": "mobilerun_core.domains",
    "PhoneNumbers": "mobilerun_core.domains",
    "Proxy": "mobilerun_core.domains",
    "Proxies": "mobilerun_core.domains",
    "Mailbox": "mobilerun_core.domains",
    "Credential": "mobilerun_core.domains",
    "ResourceRef": "mobilerun_core.domains",
}


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MODULES:
        return getattr(import_module(_EXPORT_MODULES[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
