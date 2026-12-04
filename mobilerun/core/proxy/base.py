"""Framework proxy products and their explicit device tools."""

from collections.abc import Awaitable, Callable, Sequence
from functools import wraps
from typing import Concatenate, Generic, ParamSpec, TypeVar

from mobilerun_core import (
    AsyncDevice,
    ConnectProxyRef,
    HttpProxy,
    ProxyStatus,
    Socks5Proxy,
)

from mobilerun.core.extensions import Extension, function
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.models.context import ContextItem
from mobilerun.utils.redaction import secret_scope

P = TypeVar("P", bound=ConnectProxyRef | HttpProxy | Socks5Proxy, covariant=True)
_Receiver = TypeVar("_Receiver", bound=Extension)
_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


def _device_tool(
    method: Callable[Concatenate[_Receiver, _Args], Awaitable[_Result]],
) -> Callable[Concatenate[_Receiver, _Args], Awaitable[_Result]]:
    """Expose the public method's signature, but resolve overrides at dispatch."""

    @wraps(method)
    async def dispatch(
        self: _Receiver, /, *args: _Args.args, **kwargs: _Args.kwargs
    ) -> _Result:
        return await getattr(self, method.__name__)(*args, **kwargs)

    return function(dispatch)


class Proxy(Extension, Generic[P]):
    """A selected proxy product, optionally used with an explicitly supplied phone."""

    default_name = "proxy"
    requires = frozenset({"set_proxy", "proxy_status"})

    def __init__(
        self, value: P, *, device: AsyncDevice | None = None, name: str | None = None
    ) -> None:
        super().__init__(name=name)
        self._phone = device
        self._value = value

    def check_bind(self, device: AsyncDevice, *, native: bool = True) -> None:
        """Validate that this device can use the selected proxy value."""
        super().check_bind(device, native=native)
        if self._phone is None or self._phone is not device:
            raise ExtensionBindError(
                f"Proxy {self.name!r} must be bound to the supplied device"
            )
        if not native:
            return
        value = self.as_device_proxy()
        if not isinstance(value, device.proxy_types):
            raise ExtensionBindError(
                f"The supplied device does not accept {type(value).__name__} proxies"
            )

    def as_device_proxy(self) -> P:
        """Return the core value without connecting a phone or buying capacity."""
        return self._value

    def _require_phone(self) -> AsyncDevice:
        if self._phone is None:
            raise ValueError(
                "Pass device= when creating a proxy extension to use its phone tools"
            )
        return self._phone

    async def apply(self, *, replace: bool = False) -> None:
        """Apply this proxy to the selected phone; replacement must be explicit."""
        value = self.as_device_proxy()
        phone = self._require_phone()
        if isinstance(value, Socks5Proxy):
            with secret_scope(
                *(
                    secret.reveal()
                    for secret in (value.user, value.password)
                    if secret is not None
                )
            ):
                await phone.set_proxy(value, replace=replace)
        else:
            await phone.set_proxy(value, replace=replace)

    async def clear(self) -> None:
        """Clear the selected phone's proxy; Android ADB only."""
        await self._require_phone().clear_proxy()

    async def status(self) -> ProxyStatus:
        """Read the selected phone's proxy status without credentials."""
        return await self._require_phone().proxy_status()

    _apply_tool = _device_tool(apply)
    _clear_tool = _device_tool(clear)
    _status_tool = _device_tool(status)

    async def context(self) -> Sequence[ContextItem]:
        return (ContextItem(self.name, "proxy", {"product": type(self).__name__}),)
