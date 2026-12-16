"""Use existing rotating residential Connect capacity."""

from typing import Self

from mobilerun_core import AsyncDevice

from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.proxy._connect import _CloudConnectProxy


class CloudRotatingProxy(_CloudConnectProxy):
    """A single existing rotating residential Connect proxy."""

    _catalogue_type = "residential"

    @classmethod
    async def create(
        cls,
        country: str,
        *,
        client: AsyncMobilerun | None = None,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> Self:
        """Bind an existing active server-side residential proxy; never buy one."""
        country = country.strip().lower() if isinstance(country, str) else country
        async for item in cls.list(
            country=country, proxy_type="residential", client=client
        ):
            if (
                item.status == "active"
                and item.type == "residential"
                and item.country.lower() == country
            ):
                return cls(item.ref, client=client, device=device, name=name)
        raise LookupError(
            "No active residential Connect proxy found in the requested country"
        )
