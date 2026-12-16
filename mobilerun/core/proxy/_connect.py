"""Shared handle for a single existing Connect proxy."""

from collections.abc import AsyncIterator
from typing import ClassVar

from mobilerun_core import AsyncDevice, ConnectProxyRef

from mobilerun.clients.cloud.resources.proxies import Proxies, ProxyListOptions
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.proxy.base import Proxy
from mobilerun.errors.cloud import CloudResourceNotFound
from mobilerun.models.proxy import ProxyProduct, ProxyProductType
from mobilerun.utils.cloud.errors import account_call
from mobilerun.utils.cloud.products import proxy_product


class _CloudConnectProxy(Proxy[ConnectProxyRef]):
    """A single Connect proxy reference, optionally bound to a device."""

    is_cloud = True
    _catalogue_type: ClassVar[ProxyProductType | None] = None

    def __init__(
        self,
        ref: str | ConnectProxyRef,
        *,
        client: AsyncMobilerun | None = None,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> None:
        value = ConnectProxyRef(ref) if isinstance(ref, str) else ref
        if not isinstance(value, ConnectProxyRef) or not value.id.strip():
            raise ValueError("A non-empty Connect proxy reference is required")
        super().__init__(value, device=device, name=name)
        self._client = client

    @property
    def id(self) -> str:
        """The Connect proxy ID, not a credential."""
        return self._value.id

    async def release(self) -> None:
        """Explicitly release this Connect proxy without changing device routing."""
        await account_call(Proxies(client=self._client).cancel(self.id))

    @classmethod
    async def list(
        cls,
        *,
        included_only: bool = False,
        country: str | None = None,
        proxy_type: ProxyProductType | None = None,
        client: AsyncMobilerun | None = None,
    ) -> AsyncIterator[ProxyProduct]:
        """Stream credential-free account products across all catalogue pages."""
        if cls._catalogue_type is not None:
            if proxy_type is not None and proxy_type != cls._catalogue_type:
                return
            proxy_type = cls._catalogue_type

        filters: ProxyListOptions = {"page": 1, "page_size": 100}
        if country is not None:
            filters["country"] = (
                country.strip().lower() if isinstance(country, str) else country
            )
        if proxy_type is not None:
            filters["type"] = [proxy_type]

        proxies = Proxies(client=client)
        while True:
            result = await account_call(
                proxies.list(included_only=included_only, **filters)
            )
            for row in result.items:
                if proxy_type is None or row.type == proxy_type:
                    yield proxy_product(row)
            if not result.pagination.has_next:
                return
            filters["page"] += 1

    @classmethod
    async def get(
        cls, id: str, *, client: AsyncMobilerun | None = None
    ) -> ProxyProduct:
        """Read account product status, not the proxy status of a phone."""
        ref = ConnectProxyRef(id)
        row = await account_call(Proxies(client=client).retrieve(ref.id))
        if cls._catalogue_type is not None and row.type != cls._catalogue_type:
            raise CloudResourceNotFound(operation="Retrieve Connect proxy", status=404)
        return proxy_product(row)
