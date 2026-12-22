"""Shared Mobilerun device framework; LLM APIs live in the agents package."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mobilerun.clients.cloud.billing.checkout import checkout as checkout
    from mobilerun.config.settings import PLUGIN_API_VERSION as PLUGIN_API_VERSION

from mobilerun.config.user_config import (
    DeviceConfig as DeviceConfig,
)
from mobilerun.config.user_config import (
    LoggingConfig as LoggingConfig,
)
from mobilerun.config.user_config import (
    MobileConfig as MobileConfig,
)
from mobilerun.version import __version__ as __version__

_EAGER_EXPORTS = (
    "__version__",
    "DeviceConfig",
    "LoggingConfig",
    "MobileConfig",
)

__all__ = [*_EAGER_EXPORTS, "checkout", "PLUGIN_API_VERSION"]


def __getattr__(name: str) -> Any:
    if name == "PLUGIN_API_VERSION":
        return import_module("mobilerun.config.settings").PLUGIN_API_VERSION
    if name == "checkout":
        return import_module("mobilerun.clients.cloud.billing.checkout").checkout
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
