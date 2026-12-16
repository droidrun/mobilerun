"""Account-level Connect catalogue and commerce; no phone operations."""

from collections.abc import AsyncIterator, Callable
from typing import Protocol, TypedDict

from mobilerun_core import ConnectProxyRef

from mobilerun.clients.cloud.resources.proxies import BuyParams, Proxies
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.clients.cloud.transport.errors import account_call as _account_call
from mobilerun.errors.cloud import PaymentRequired
from mobilerun.models.checkout import CheckoutCallback
from mobilerun.models.proxy import ProxyProduct, ProxyProductType
from mobilerun.utils.checkout.presentation import CheckoutMode


def _country(value: str) -> str:
    return value.strip().lower() if isinstance(value, str) else value


class _CatalogueFilters(TypedDict, total=False):
    country: str
    type: list[ProxyProductType]


class _AccountRow(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def country(self) -> str: ...
    @property
    def status(self) -> str: ...
    @property
    def type(self) -> ProxyProductType: ...
    @property
    def billing_mode(self) -> str | None: ...


def _product(row: _AccountRow) -> ProxyProduct:
    # SDK retrieve/buy results contain credentials. Publish no endpoint, user,
    # password, or checkout URL in the account product.
    label = row.id if "://" in row.name else row.name
    return ProxyProduct(
        ConnectProxyRef(row.id),
        label,
        row.country,
        row.status,
        row.type,
        row.billing_mode,
    )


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
        result = await _account_call(
            proxies.list(
                included_only=included_only,
                page=page,
                page_size=100,
                **filters,
            )
        )
        for row in result.items:
            yield _product(row)
        if not result.pagination.has_next:
            return
        page += 1


async def get_connect_proxy(
    id: str, *, client: AsyncMobilerun | None = None
) -> ProxyProduct:
    """Read account product status, not the proxy status of a phone."""
    ref = ConnectProxyRef(id)
    return _product(await _account_call(Proxies(client=client).retrieve(ref.id)))


async def select_rotating_proxy(
    country: str, *, client: AsyncMobilerun | None = None
) -> ProxyProduct:
    """Select the first active residential proxy in the requested country."""
    country = _country(country)
    async for item in list_connect_proxies(
        country=country, proxy_type="residential", client=client
    ):
        if (
            item.status == "active"
            and item.type == "residential"
            and item.country.lower() == country
        ):
            return item
    raise LookupError(
        "No active residential Connect proxy found in the requested country"
    )


async def release_connect_proxy(
    id: str, *, client: AsyncMobilerun | None = None
) -> None:
    """Explicitly release an account proxy, including a caller-supplied ID."""
    ref = ConnectProxyRef(id)
    await _account_call(Proxies(client=client).cancel(ref.id))


async def purchase_connect_proxy(
    country: str,
    *,
    proxy_type: ProxyProductType = "residential",
    client: AsyncMobilerun | None = None,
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
        result = await _account_call(
            Proxies(client=client).buy(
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

        async def resume_pending(timeout: float) -> ProxyProduct:
            return _product(await _account_call(pending.wait_until_paid(timeout)))

    else:
        return _product(result)

    raise PaymentRequired(pending.checkout, resume_pending) from None
