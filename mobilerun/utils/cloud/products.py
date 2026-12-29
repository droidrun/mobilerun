"""Convert SDK rows to credential-free cloud product records."""

from typing import Protocol

from mobilerun_core import ConnectProxyRef

from mobilerun.models.proxy import ProxyProduct, ProxyProductType


class _ProxyRow(Protocol):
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


def proxy_product(row: _ProxyRow) -> ProxyProduct:
    label = row.id if "://" in row.name else row.name
    return ProxyProduct(
        ConnectProxyRef(row.id),
        label,
        row.country,
        row.status,
        row.type,
        row.billing_mode,
    )
