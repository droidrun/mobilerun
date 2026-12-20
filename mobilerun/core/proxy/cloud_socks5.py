"""Framework 1.x compatibility import for CloudSocks5Proxy."""

from .legacy.base import Proxy
from .legacy.cloud_socks5 import CloudSocks5Proxy

__all__ = ["Proxy", "CloudSocks5Proxy"]
