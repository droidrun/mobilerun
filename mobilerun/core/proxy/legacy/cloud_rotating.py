"""Create or select rotating residential Connect capacity."""

from typing import ClassVar, Self

from mobilerun_core import Device

from mobilerun.core.proxy.account import select_rotating_proxy
from mobilerun.core.proxy.legacy.cloud_fixed import CloudFixedProxy
from mobilerun.models.proxy import ProxyProductType


class CloudRotatingProxy(CloudFixedProxy):
    """Await creation or select existing residential proxy capacity."""

    _purchase_type: ClassVar[ProxyProductType] = "residential"

    @classmethod
    async def select(
        cls,
        country: str,
        *,
        device: Device | None = None,
        name: str | None = None,
    ) -> Self:
        """Select the first active residential proxy in this country."""
        ref = await select_rotating_proxy(country)
        return cls(ref, device=device, name=name)
