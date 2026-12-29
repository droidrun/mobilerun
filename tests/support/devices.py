"""In-memory core device fake; never connects to a phone or service."""

from base64 import b64decode
from collections.abc import Collection, Mapping
from copy import deepcopy
from os import PathLike
from pathlib import Path
from typing import Any

from mobilerun_core import Device, DriverDevice

_PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)
_SUPPORTED = frozenset(
    {
        "tap",
        "swipe",
        "drag",
        "input_text",
        "press_button",
        "start_app",
        "stop_app",
        "uninstall_app",
        "open_deep_link",
        "get_apps",
        "get_ui_tree",
        "screenshot",
        "push_file",
        "pull_file",
        "get_date",
    }
)


class FakeDriver:
    """Scriptable independent core driver; all calls are local and ordered."""

    def __init__(
        self,
        *,
        platform: str = "android",
        device_id: str = "memory",
        supported: Collection[str] = _SUPPORTED,
        ui_tree: dict[str, Any] | None = None,
        screenshot_bytes: bytes = _PNG,
        apps: list[dict[str, Any]] | None = None,
        files: Mapping[str, bytes] | None = None,
        clipboard: str = "",
        failures: Mapping[str, Exception] | None = None,
    ) -> None:
        self.platform = platform
        self.device_id = device_id
        self.supported = set(supported)
        self.supported_buttons = {"home", "back", "recent", "enter"}
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.ui_tree = (
            deepcopy(ui_tree)
            if ui_tree is not None
            else {
                "phone_state": {"packageName": "example.app"},
                "device_context": {"screen_bounds": {"width": 100, "height": 200}},
                "a11y_tree": [
                    {
                        "className": "EditText",
                        "isEditable": True,
                        "isFocused": True,
                        "boundsInScreen": {
                            "left": 10,
                            "top": 20,
                            "right": 30,
                            "bottom": 40,
                        },
                    }
                ],
            }
        )
        self.screenshot_bytes = screenshot_bytes
        self.apps = deepcopy(apps) if apps is not None else []
        self.files = dict(files or {})
        self.clipboard = clipboard
        self.failures = dict(failures or {})

    def _record(self, name: str, *args: object, **kwargs: object) -> None:
        self.calls.append((name, args, kwargs))
        if name in self.failures:
            raise self.failures[name]

    async def tap(self, x: int, y: int) -> None:
        self._record("tap", x, y)

    async def input_text(
        self, text: str, *, clear: bool = False, humanize: bool = False, wpm: int = 0
    ) -> bool:
        self._record("input_text", text, clear=clear, humanize=humanize, wpm=wpm)
        return True

    async def press_button(self, name: str) -> None:
        self._record("press_button", name)

    async def swipe(
        self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: float
    ) -> None:
        self._record("swipe", x1, y1, x2, y2, duration_ms=duration_ms)

    async def drag(
        self, x1: int, y1: int, x2: int, y2: int, *, duration: float
    ) -> None:
        self._record("drag", x1, y1, x2, y2, duration=duration)

    async def start_app(self, app_id: str, *, activity: str | None = None) -> str:
        self._record("start_app", app_id, activity=activity)
        return app_id

    async def stop_app(self, app_id: str) -> None:
        self._record("stop_app", app_id)

    async def uninstall_app(self, app_id: str) -> None:
        self._record("uninstall_app", app_id)

    async def open_deep_link(
        self, link: str, *, package: str | None = None, action: str | None = None
    ) -> None:
        self._record("open_deep_link", link, package=package, action=action)

    async def get_apps(self, *, include_system: bool) -> list[dict[str, Any]]:
        self._record("get_apps", include_system=include_system)
        return deepcopy(self.apps)

    async def get_ui_tree(self, *, filter: bool = True) -> dict[str, Any]:
        self._record("get_ui_tree", filter=filter)
        return deepcopy(self.ui_tree)

    async def screenshot(self, *, hide_overlay: bool = False) -> bytes:
        self._record("screenshot", hide_overlay=hide_overlay)
        return self.screenshot_bytes

    async def get_date(self) -> str:
        self._record("get_date")
        return "2026-01-01T00:00:00Z"

    async def push_file(
        self, source: bytes | str | PathLike[str], device_path: str
    ) -> None:
        self._record("push_file", source, device_path)
        self.files[device_path] = (
            source if isinstance(source, bytes) else Path(source).read_bytes()
        )

    async def pull_file(self, device_path: str) -> bytes:
        self._record("pull_file", device_path)
        return self.files[device_path]

    async def get_clipboard(self) -> str:
        self._record("get_clipboard")
        return self.clipboard

    async def set_clipboard(self, text: str) -> None:
        self._record("set_clipboard", text)
        self.clipboard = text


def inventory_rows(fetch):
    """Expose recorded DeviceInfo rows through a collection's async iterator."""
    from types import SimpleNamespace

    async def inventory(self):
        for row in await fetch():
            yield SimpleNamespace(id=row.id, info=lambda row=row: row)

    return inventory


def fake_device(
    *,
    driver: object | None = None,
    platform: str = "android",
    **from_driver_options: Any,
) -> Device:
    """Wrap a supplied driver or create a default one without accessing hardware."""
    from_driver_options.setdefault("platform_hint", platform)
    return DriverDevice.from_driver(
        FakeDriver(platform=platform) if driver is None else driver,
        **from_driver_options,
    )
