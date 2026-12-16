"""Use an existing Mobilerun Connect proxy."""

from mobilerun_core import AsyncDevice, ConnectProxyRef

from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.proxy.base import Proxy


class CloudFixedProxy(Proxy[ConnectProxyRef]):
    """A single existing Connect proxy, never purchased or released here."""

    is_cloud = True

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
