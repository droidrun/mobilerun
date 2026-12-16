"""Select, buy, and use proxy products with core phones."""

from .account import (
    create_connect_proxy,
    create_rotating_proxy,
    get_connect_proxy,
    list_connect_proxies,
    release_connect_proxy,
)
from .base import Proxy
from .cloud_fixed import CloudFixedProxy
from .cloud_rotating import CloudRotatingProxy
from .cloud_socks5 import CloudSocks5Proxy

__all__ = [
    "Proxy",
    "CloudRotatingProxy",
    "CloudFixedProxy",
    "CloudSocks5Proxy",
    "get_connect_proxy",
    "list_connect_proxies",
    "create_connect_proxy",
    "create_rotating_proxy",
    "release_connect_proxy",
]
