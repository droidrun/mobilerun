"""Framework-local resources and screen tools."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "DictCredentials": "mobilerun.core.credentials",
    "EnvCredentials": "mobilerun.core.credentials",
    "FileCredentials": "mobilerun.core.credentials",
    "ScreenProvider": "mobilerun.core.screen",
}
__all__ = list(_EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
