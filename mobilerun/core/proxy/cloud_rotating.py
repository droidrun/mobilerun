"""Create or select rotating residential Connect capacity."""

from typing import ClassVar, Self

from mobilerun_core import AsyncDevice

from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.proxy.account import _country, list_connect_proxies
from mobilerun.core.proxy.cloud_fixed import CloudFixedProxy
from mobilerun.models.proxy import ProxyProductType


class CloudRotatingProxy(CloudFixedProxy):
    """Await creation or select existing residential proxy capacity."""

    _purchase_type: ClassVar[ProxyProductType] = "residential"

    @classmethod
    async def select(
        cls,
        country: str,
        *,
        device: AsyncDevice | None = None,
        client: AsyncMobilerun | None = None,
        name: str | None = None,
    ) -> Self:
        """Select the first active residential proxy in this country."""
        country = _country(country)
        async for item in list_connect_proxies(
            country=country, proxy_type="residential", client=client
        ):
            if (
                item.status == "active"
                and item.type == "residential"
                and item.country.lower() == country
            ):
                return cls(item.ref, device=device, name=name, client=client)
        raise LookupError(
            "No active residential Connect proxy found in the requested country"
        )
