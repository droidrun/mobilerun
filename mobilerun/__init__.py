"""Shared Mobilerun device framework; LLM APIs live in the agents package."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mobilerun.clients.cloud.transport.client import AsyncMobilerun as CloudClient
    from mobilerun.core import (
        CloudFixedProxy as CloudFixedProxy,
    )
    from mobilerun.core import (
        CloudRotatingProxy as CloudRotatingProxy,
    )
    from mobilerun.core import (
        CloudSocks5Proxy as CloudSocks5Proxy,
    )
    from mobilerun.core import (
        Workspace as Workspace,
    )

from mobilerun.config.user_config import (
    DeviceConfig as DeviceConfig,
)
from mobilerun.config.user_config import (
    LoggingConfig as LoggingConfig,
)
from mobilerun.config.user_config import (
    MobileConfig as MobileConfig,
)
from mobilerun.version import PLUGIN_API_VERSION as PLUGIN_API_VERSION
from mobilerun.version import __version__ as __version__

_EAGER_EXPORTS = (
    "__version__",
    "DeviceConfig",
    "LoggingConfig",
    "MobileConfig",
    "PLUGIN_API_VERSION",
)

_CORE_EXPORTS = (
    "Workspace",
    "CloudFixedProxy",
    "CloudRotatingProxy",
    "CloudSocks5Proxy",
)

__all__ = [*_EAGER_EXPORTS, *_CORE_EXPORTS, "CloudClient"]


def __getattr__(name: str) -> Any:
    if name == "CloudClient":
        return import_module("mobilerun.clients.cloud.transport.client").AsyncMobilerun
    if name in _CORE_EXPORTS:
        return getattr(import_module("mobilerun.core"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
