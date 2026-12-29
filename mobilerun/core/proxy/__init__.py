"""Explicit proxy selection and local configuration."""

from .account import (
    get_connect_proxy,
    list_connect_proxies,
    purchase_connect_proxy,
    release_connect_proxy,
    select_rotating_proxy,
)
from .base import Proxy
from .cloud_fixed import CloudFixedProxy
from .cloud_rotating import CloudRotatingProxy
from .cloud_socks5 import CloudSocks5Proxy
from .grants import apply_proxy
from .local import socks5_from_url

__all__ = [
    "Proxy",
    "CloudFixedProxy",
    "CloudRotatingProxy",
    "CloudSocks5Proxy",
    "purchase_connect_proxy",
    "apply_proxy",
    "get_connect_proxy",
    "list_connect_proxies",
    "release_connect_proxy",
    "select_rotating_proxy",
    "socks5_from_url",
]
