"""Bind a fixed subset of native actions before entering an operator loop."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

from mobilerun_core import Device as Device
from mobilerun_core import DeviceDisconnectedError as DeviceDisconnectedError
from mobilerun_core import DeviceInfo, DriverDevice, StaleElement, UnsupportedOperation
from pydantic import BaseModel

from mobilerun.core.screen import ScreenOptions, ScreenSnapshot
from mobilerun.models.tool_call import ToolCall
from mobilerun.utils.tools.dispatch import run_tool


@dataclass(frozen=True)
class RunFacts:
    platform: str
    tree_supported: bool = True
    buttons: tuple[str, ...] = ()
    device_id: str = ""
    _info: DeviceInfo | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )

    # Selectors written for mobilerun-agents 0.1.0 read these attributes on the device.
    def info(self) -> DeviceInfo:
        return self._info or DeviceInfo(id=self.device_id, platform=self.platform)

    @property
    def state_provider(self) -> RunFacts:
        return self

    @classmethod
    def from_device(cls, device: Device) -> RunFacts:
        info = device.info()
        return cls(
            info.platform,
            device.state_provider.tree_supported,
            tuple(device.capabilities["buttons"]),
            info.id,
            _info=info,
        )


def requires_device(annotation: object) -> bool:
    """Recognize the framework injection point without exposing a device to a workflow."""
    return annotation is Device


class ObservationUnavailable(Exception):
    """The selected provider cannot produce the requested evidence."""


def observation_callback(
    device: Device,
    *,
    resources: Collection[object] = (),
    mask: bool = False,
    options: ScreenOptions | None = None,
) -> Callable[..., Awaitable[ScreenSnapshot]]:
    from mobilerun.core.screen import ScreenProvider

    provider = ScreenProvider(
        device, resources=tuple(resources), mask=mask, options=options
    )

    async def observe(*, screenshot: bool | None = None) -> ScreenSnapshot:
        try:
            return await provider.observe(screenshot=screenshot)
        except UnsupportedOperation:
            raise ObservationUnavailable from None

    return observe


class InvalidOperation(ValueError):
    """Fixed feedback safe to show to an operator."""


@dataclass(frozen=True)
class BoundAction:
    name: str
    description: str
    arguments: type[BaseModel]
    invoke: Callable[[dict[str, Any], ScreenSnapshot | None], Awaitable[object]]


def _bind(device: Device, name: str, wait_duration: float) -> BoundAction:
    spec = DriverDevice.native_actions()[name]
    operation = getattr(device, name)

    async def dispatch(args: dict[str, Any], screen: ScreenSnapshot | None) -> object:
        if not device.supports(name):
            raise InvalidOperation("Operation unavailable on the current device")
        if name == "wait":
            await operation(wait_duration)
            return None
        if name == "list_apps":
            apps = await operation(include_system_apps=args["include_system"])
            return [asdict(app) for app in apps]
        if name == "tap_element":
            if screen is None:
                raise StaleElement("The displayed element is no longer available")
            await operation(screen.element(args["index"]))
            return None
        if name == "open_deep_link":
            url = urlsplit(args["deep_link"])
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.password is not None
            ):
                raise InvalidOperation(
                    "Expected an HTTP(S) URL without embedded credentials"
                )
        if (
            name == "swipe"
            and args["ms"] is not None
            and device.info().backend == "cloud"
        ):
            duration = args["ms"]
            if not duration.is_integer() or duration < 10:
                raise InvalidOperation(
                    "Cloud swipe duration must be a whole number of milliseconds (minimum 10)"
                )
            args["ms"] = int(duration)
        return await operation(**args)

    async def invoke(args: dict[str, Any], screen: ScreenSnapshot | None) -> object:
        try:
            return await dispatch(args, screen)
        except StaleElement:
            raise InvalidOperation(
                "StaleElement: observe the screen and select again"
            ) from None
        except UnsupportedOperation:
            raise InvalidOperation(
                "UnsupportedOperation: this device cannot perform the action"
            ) from None

    async def invoke_tool(
        args: dict[str, Any], screen: ScreenSnapshot | None
    ) -> object:
        return await run_tool(
            lambda: ToolCall(name, name, args, "native"), lambda: invoke(args, screen)
        )

    return BoundAction(name, spec.description, spec.arguments, invoke_tool)


NATIVE_NAMES = (
    "tap",
    "tap_element",
    "swipe",
    "drag",
    "type",
    "key",
    "wait",
    "start_app",
    "stop_app",
    "list_apps",
    "open_deep_link",
)


def bind_actions(
    device: Device, names: Collection[str], *, wait_duration: float
) -> Iterator[BoundAction]:
    """Only explicitly selected supported actions can be bound."""
    for name in NATIVE_NAMES:
        if name in names and device.supports(name):
            yield _bind(device, name, wait_duration)
