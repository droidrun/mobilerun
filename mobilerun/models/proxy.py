"""Account product metadata; device proxy values belong to mobilerun-core."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

from mobilerun_core import ConnectProxyRef

ProxyProductType: TypeAlias = Literal["dedicated_residential", "residential", "mobile"]


@dataclass(frozen=True)
class ProxyProduct:
    """Credential-free account catalogue entry, not a device proxy value."""

    ref: ConnectProxyRef
    name: str
    country: str
    status: str
    type: ProxyProductType
    billing_mode: str | None
