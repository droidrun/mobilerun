"""Common interfaces shared by the Mobilerun framework."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mobilerun.core.proxy import (
        CloudFixedProxy,
        CloudRotatingProxy,
        CloudSocks5Proxy,
    )
    from mobilerun.core.workspace import Workspace

__all__ = [
    "Workspace",
    "CloudFixedProxy",
    "CloudRotatingProxy",
    "CloudSocks5Proxy",
]


_EXPORT_MODULES = {
    "Workspace": "mobilerun.core.workspace",
    **{name: "mobilerun.core.proxy" for name in __all__ if name != "Workspace"},
}


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MODULES:
        return getattr(import_module(_EXPORT_MODULES[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
