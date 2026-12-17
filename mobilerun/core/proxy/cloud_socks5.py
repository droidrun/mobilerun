"""Bring your own SOCKS5 endpoint without exposing its credentials."""

from typing import Self
from urllib.parse import unquote, urlsplit

from mobilerun_core import AsyncDevice, Secret, Socks5Proxy

from mobilerun.core.proxy.base import Proxy


class CloudSocks5Proxy(Proxy[Socks5Proxy]):
    is_cloud = True

    def __init__(
        self,
        host: str,
        port: int,
        user: str | None = None,
        password: str | None = None,
        *,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> None:
        value = Socks5Proxy(
            host,
            port,
            user=Secret(user) if user is not None else None,
            password=Secret(password) if password is not None else None,
        )
        super().__init__(value, device=device, name=name)

    @classmethod
    def from_url(
        cls, url: str, *, device: AsyncDevice | None = None, name: str | None = None
    ) -> Self:
        """Parse a SOCKS5 URL, including optional percent-encoded credentials."""
        try:
            parts = urlsplit(url)
            host, port = parts.hostname, parts.port
            if (
                parts.scheme == "socks5"
                and host
                and port
                and parts.path in ("", "/")
                and not parts.query
                and not parts.fragment
            ):
                return cls(
                    host,
                    port,
                    unquote(parts.username) if parts.username is not None else None,
                    unquote(parts.password) if parts.password is not None else None,
                    device=device,
                    name=name,
                )
        except ValueError:
            pass
        raise ValueError("Invalid SOCKS5 proxy URL")
