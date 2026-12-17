"""Convert SDK rows to credential-free cloud product records."""

from typing import Protocol

from mobilerun_core import ConnectProxyRef

from mobilerun.models.mailbox import MailboxProduct
from mobilerun.models.phone_number import NumberProduct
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


class _MailboxRow(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def address(self) -> str | None: ...
    @property
    def status(self) -> str: ...


def mailbox_product(row: _MailboxRow) -> MailboxProduct:
    return MailboxProduct(row.id, row.address, row.status)


class _Binding(Protocol):
    @property
    def device_id(self) -> str: ...


class _NumberRow(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def phone_number(self) -> str | None: ...
    @property
    def country_code(self) -> str | None: ...
    @property
    def state(self) -> str: ...
    @property
    def label(self) -> str | None: ...
    @property
    def device_binding(self) -> _Binding | None: ...


def phone_number_product(row: _NumberRow) -> NumberProduct:
    return NumberProduct(
        row.id,
        row.phone_number,
        row.country_code,
        row.state,
        row.label,
        row.device_binding.device_id if row.device_binding else None,
    )
