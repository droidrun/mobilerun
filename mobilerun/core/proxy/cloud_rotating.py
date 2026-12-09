"""Choose existing rotating residential Connect capacity."""

from typing import ClassVar, Self

from mobilerun_core import AsyncDevice

from mobilerun.core.proxy.account import _country, list_connect_proxies
from mobilerun.core.proxy.cloud_fixed import CloudFixedProxy
from mobilerun.models.proxy import ProxyProductType


class CloudRotatingProxy(CloudFixedProxy):
    """Choose a residential proxy by country, without making a purchase."""

    _purchase_type: ClassVar[ProxyProductType] = "residential"

    @classmethod
    async def select(
        cls,
        country: str,
        *,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> Self:
        """Select the first active residential proxy in this country."""
        country = _country(country)
        async for item in list_connect_proxies(
            country=country, proxy_type="residential"
        ):
            if (
                item.status == "active"
                and item.type == "residential"
                and item.country.lower() == country
            ):
                return cls(item.ref, device=device, name=name)
        raise LookupError(
            "No active residential Connect proxy found in the requested country"
        )
