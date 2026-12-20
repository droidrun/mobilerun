"""Bring your own SOCKS5 endpoint without exposing its credentials."""

from typing import Self

from mobilerun_core import Device, Secret, Socks5Proxy

from mobilerun.core.proxy.legacy.base import Proxy
from mobilerun.core.proxy.local import socks5_from_url


class CloudSocks5Proxy(Proxy[Socks5Proxy]):
    def __init__(
        self,
        host: str,
        port: int,
        user: str | Secret | None = None,
        password: str | Secret | None = None,
        *,
        device: Device | None = None,
        name: str | None = None,
    ) -> None:
        value = Socks5Proxy(
            host,
            port,
            user=Secret(user) if isinstance(user, str) else user,
            password=Secret(password) if isinstance(password, str) else password,
        )
        super().__init__(value, device=device, name=name)

    @classmethod
    def from_url(
        cls, url: str, *, device: Device | None = None, name: str | None = None
    ) -> Self:
        """Parse a SOCKS5 URL, including optional percent-encoded credentials."""
        value = socks5_from_url(url)
        return cls(
            value.host,
            value.port,
            value.user,
            value.password,
            device=device,
            name=name,
        )
