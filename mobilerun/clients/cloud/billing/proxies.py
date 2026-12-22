"""Connect proxy purchases and billing-aware catalogue reads."""

from mobilerun_core import AsyncMobilerun
from mobilerun_core.models.proxy import ProxyProductType
from mobilerun_sdk import omit
from mobilerun_sdk.types.connect.proxy_list_response import Item


async def list_proxies(
    run: AsyncMobilerun,
    *,
    included: bool = False,
    country: str | None = None,
    proxy_type: ProxyProductType | None = None,
) -> list[Item]:
    """List catalogue rows, filtering by billing mode before returning them."""
    page = 1
    items: list[Item] = []
    while True:
        response = await run.client.connect.proxies.list(
            page=page,
            page_size=100,
            country=country if country is not None else omit,
            type=[proxy_type] if proxy_type is not None else omit,
        )
        items.extend(
            row
            for row in response.items
            if (not included or row.billing_mode == "included")
            and (proxy_type is None or row.type == proxy_type)
            and (country is None or row.country.lower() == country)
        )
        if not response.pagination.has_next:
            return items
        page += 1
