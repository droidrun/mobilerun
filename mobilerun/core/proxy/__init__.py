"""Select, buy, and use proxy products with core phones."""

from .base import Proxy
from .cloud_fixed import CloudFixedProxy
from .cloud_rotating import CloudRotatingProxy
from .cloud_socks5 import CloudSocks5Proxy

__all__ = [
    "Proxy",
    "CloudRotatingProxy",
    "CloudFixedProxy",
    "CloudSocks5Proxy",
]
