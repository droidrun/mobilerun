"""Account-level Connect catalogue and commerce; no phone operations."""

from collections.abc import AsyncIterator, Callable
from typing import TypedDict

from mobilerun_core import ConnectProxyRef

from mobilerun.clients.cloud.resources.proxies import BuyParams, Proxies
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.errors.cloud import PaymentRequired
from mobilerun.models.checkout import CheckoutCallback
from mobilerun.models.proxy import ProxyProduct, ProxyProductType
from mobilerun.utils.checkout.presentation import CheckoutMode
from mobilerun.utils.cloud.errors import account_call
from mobilerun.utils.cloud.products import proxy_product


def _country(value: str) -> str:
    return value.strip().lower() if isinstance(value, str) else value


class _CatalogueFilters(TypedDict, total=False):
    country: str
    type: list[ProxyProductType]


async def list_connect_proxies(
    *,
    included_only: bool = False,
    country: str | None = None,
    proxy_type: ProxyProductType | None = None,
    client: AsyncMobilerun | None = None,
) -> AsyncIterator[ProxyProduct]:
    """Stream credential-free account products across all catalogue pages."""
    filters: _CatalogueFilters = {}
    if country is not None:
        filters["country"] = _country(country)
    if proxy_type is not None:
        filters["type"] = [proxy_type]

    proxies = Proxies(client=client)
    page = 1
    while True:
        result = await account_call(
            proxies.list(
                included_only=included_only,
                page=page,
                page_size=100,
                **filters,
            )
        )
        for row in result.items:
            if proxy_type is None or row.type == proxy_type:
                yield proxy_product(row)
        if not result.pagination.has_next:
            return
        page += 1


async def get_connect_proxy(
    id: str, *, client: AsyncMobilerun | None = None
) -> ProxyProduct:
    """Read account product status, not the proxy status of a phone."""
    ref = ConnectProxyRef(id)
    return proxy_product(await account_call(Proxies(client=client).retrieve(ref.id)))


async def release_connect_proxy(
    id: str, *, client: AsyncMobilerun | None = None
) -> None:
    """Explicitly release an account proxy, including a caller-supplied ID."""
    ref = ConnectProxyRef(id)
    await account_call(Proxies(client=client).cancel(ref.id))


async def select_rotating_proxy(
    country: str, *, client: AsyncMobilerun | None = None
) -> ConnectProxyRef:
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
            return item.ref
    raise LookupError(
        "No active residential Connect proxy found in the requested country"
    )


async def purchase_connect_proxy(
    country: str,
    *,
    proxy_type: ProxyProductType = "residential",
    product_name: str | None = None,
    checkout: CheckoutMode = "error",
    payment_timeout: float = 600,
    on_checkout: CheckoutCallback | None = None,
    _on_created: Callable[[str], None] | None = None,
) -> ProxyProduct:
    """Buy a persistent account proxy (may charge); release it explicitly."""
    if product_name is not None and "://" in product_name:
        raise ValueError("Use a display name, not a URL, for the proxy product")
    params: BuyParams = {}
    if product_name is not None:
        params["name"] = product_name
    try:
        result = await account_call(
            Proxies().buy(
                _country(country),
                type=proxy_type,
                checkout=checkout,
                payment_timeout=payment_timeout,
                on_checkout=on_checkout,
                _on_created=_on_created,
                **params,
            )
        )
    except PaymentRequired as error:
        pending = error
    else:
        return proxy_product(result)

    async def resume(timeout: float) -> ProxyProduct:
        return proxy_product(await account_call(pending.wait_until_paid(timeout)))

    raise PaymentRequired(pending.checkout, resume)
