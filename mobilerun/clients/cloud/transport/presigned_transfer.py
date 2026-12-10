"""Owned HTTPX clients for signed transfers, separate from the account SDK."""

import asyncio
import ipaddress
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

import httpx

from mobilerun.utils.network.quiet import quiet_transport_logs


class SignedHTTP:
    """Keep signed URLs out of transport logs for the lifetime of a transfer."""

    @staticmethod
    def _public_address(value: str) -> bool:
        address = ipaddress.ip_address(value)
        if isinstance(address, ipaddress.IPv6Address):
            if address.is_site_local:
                return False
            if address.ipv4_mapped is not None:
                address = address.ipv4_mapped
        return not (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_multicast
            or address.is_reserved
            or address.is_unspecified
            or not address.is_global
        )

    @staticmethod
    @asynccontextmanager
    async def open(client: httpx.AsyncClient) -> AsyncIterator[httpx.AsyncClient]:
        """Open and close the owned transfer client in a quiet task scope."""
        with quiet_transport_logs():
            async with client as opened:
                yield opened

    @staticmethod
    async def download(url: str) -> bytes:
        """Download over HTTPS, checking every redirect target before use."""
        async with SignedHTTP.open(
            httpx.AsyncClient(follow_redirects=False, trust_env=False)
        ) as client:
            target = httpx.URL(url)
            for _ in range(6):
                host = target.host
                if (
                    target.scheme != "https"
                    or not host
                    or host.lower().rstrip(".") == "localhost"
                ):
                    raise ValueError("Unsafe screenshot URL")
                try:
                    ipaddress.ip_address(host)
                except ValueError:
                    pass
                else:
                    raise ValueError("Unsafe screenshot URL")
                addresses = await asyncio.to_thread(
                    socket.getaddrinfo,
                    host,
                    target.port or 443,
                    type=socket.SOCK_STREAM,
                )
                if not addresses or any(
                    not SignedHTTP._public_address(cast(str, item[4][0]))
                    for item in addresses
                ):
                    raise ValueError("Unsafe screenshot URL")
                response = await client.get(target)
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Invalid screenshot redirect")
                    target = target.join(location)
                    continue
                response.raise_for_status()
                return response.content
            raise ValueError("Too many screenshot redirects")
