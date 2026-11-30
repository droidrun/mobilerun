"""Account-level Connect catalogue and commerce; no phone operations."""

from collections.abc import AsyncIterator, Awaitable
from typing import Protocol, TypedDict, TypeVar

from mobilerun_core import ConnectProxyRef

from mobilerun.clients.cloud.proxies import BuyParams, Proxies
from mobilerun.config.settings import get_settings
from mobilerun.errors.cloud import CloudAPIError, PaymentRequired
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import CheckoutCallback
from mobilerun.models.proxy import ProxyProduct, ProxyProductType
from mobilerun.utils.checkout.presentation import CheckoutMode
from mobilerun.utils.redaction import mask_url

T = TypeVar("T")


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
    label = mask_url(row.name) if "://" in row.name else row.name
    return ProxyProduct(
        ConnectProxyRef(row.id),
        label,
        row.country,
        row.status,
        row.type,
        row.billing_mode,
    )


async def _account_call(operation: Awaitable[T]) -> T:
    try:
        return await operation
    except CloudAPIError as error:
        # The adapter's public message is sanitized, but its SDK cause can
        # contain an entire proxy response. Do not expose that chain at this boundary.
        safe = error
    safe.__context__ = None
    raise safe.with_traceback(None) from None


async def list_connect_proxies(
    *,
    billing: Billing | str = Billing.NO_COMMERCE,
    included_only: bool = False,
    country: str | None = None,
    proxy_type: ProxyProductType | None = None,
) -> AsyncIterator[ProxyProduct]:
    """Stream credential-free account products across all catalogue pages."""
    filters: _CatalogueFilters = {}
    if country is not None:
        filters["country"] = country
    if proxy_type is not None:
        filters["type"] = [proxy_type]

    proxies = Proxies(billing=Billing(billing))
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
    id: str, *, billing: Billing | str = Billing.NO_COMMERCE
) -> ProxyProduct:
    """Read account product status, not the proxy status of a phone."""
    ref = ConnectProxyRef(id)
    return _product(
        await _account_call(Proxies(billing=Billing(billing)).retrieve(ref.id))
    )


async def release_connect_proxy(
    id: str, *, billing: Billing | str = Billing.NO_COMMERCE
) -> None:
    """Explicitly release an account proxy, including a caller-supplied ID."""
    ref = ConnectProxyRef(id)
    await _account_call(Proxies(billing=Billing(billing)).cancel(ref.id))


async def purchase_connect_proxy(
    country: str,
    *,
    proxy_type: ProxyProductType = "residential",
    product_name: str | None = None,
    billing: Billing | str | None = None,
    checkout: CheckoutMode = "error",
    payment_timeout: float = 600,
    on_checkout: CheckoutCallback | None = None,
) -> ProxyProduct:
    """Buy a persistent account proxy (may charge); release it explicitly."""
    mode = get_settings().MOBILERUN_BILLING if billing is None else Billing(billing)
    if product_name is not None and "://" in product_name:
        raise ValueError("Use a display name, not a URL, for the proxy product")
    params: BuyParams = {}
    if product_name is not None:
        params["name"] = product_name
    try:
        result = await _account_call(
            Proxies(billing=mode).buy(
                country,
                type=proxy_type,
                checkout=checkout,
                payment_timeout=payment_timeout,
                on_checkout=on_checkout,
                **params,
            )
        )
    except PaymentRequired as error:
        pending = error
    else:
        return _product(result)

    async def resume(timeout: float) -> ProxyProduct:
        return _product(await _account_call(pending.wait_until_paid(timeout)))

    raise PaymentRequired(pending.checkout, resume)
