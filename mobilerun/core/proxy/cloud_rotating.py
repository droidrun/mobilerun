"""Choose existing rotating residential Connect capacity."""

from typing import ClassVar, Self

from mobilerun_core import AsyncDevice

from mobilerun.core.proxy.account import list_connect_proxies
from mobilerun.core.proxy.cloud_fixed import CloudFixedProxy
from mobilerun.models.billing import Billing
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
        billing: Billing | str = Billing.NO_COMMERCE,
    ) -> Self:
        """Select the first active residential proxy in this country."""
        country = country.strip().lower()
        if len(country) != 2 or not country.isascii() or not country.isalpha():
            raise ValueError("Expected a two-letter proxy country code")
        async for item in list_connect_proxies(
            country=country, proxy_type="residential", billing=billing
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
