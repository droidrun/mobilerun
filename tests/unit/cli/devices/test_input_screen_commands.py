"""Input and screen CLI contracts through the real async core facade."""

from ast import literal_eval
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import Device, DeviceDisconnectedError

from mobilerun.cli.devices.group import device
from mobilerun.cli.devices.utils.prompts import pickers
from mobilerun.clients.cloud.transport import client as cloud_transport
from tests.support.devices import FakeDriver, fake_device

CLOUD_ID = "11111111-1111-1111-1111-111111111111"


@pytest.fixture
def factory(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    driver = FakeDriver(device_id="serial")
    connected: list[Device] = []
    inventory = AsyncMock(return_value=[])

    class Factory:
        def __init__(self, **kwargs: object) -> None:
            self.phone: Device | None = None

        async def __aenter__(self) -> "Factory":
            return self

        async def __aexit__(self, *args: object) -> None:
            if self.phone is not None:
                await self.phone.aclose()

        async def get(self, target=None, *, backend=None, id=None, **kwargs) -> Device:
            driver.device_id = id or target or "serial"
            if backend == "local-ios-http":
                driver.platform = "ios"
            self.phone = fake_device(driver=driver, platform=driver.platform)
            info = replace(
                self.phone.info(),
                backend=backend
                or ("cloud" if target == CLOUD_ID else "local-android-adb"),
            )
            monkeypatch.setattr(self.phone, "info", lambda: info)
            connected.append(self.phone)
            return self.phone

        list_devices = inventory

    from mobilerun.cli.devices.utils.connection import device as routes

    monkeypatch.setattr(routes, "LocalDevices", Factory)
    monkeypatch.setattr(routes, "CloudDevices", Factory)
    monkeypatch.setenv("MOBILERUN_API_KEY", "test")
    return SimpleNamespace(driver=driver, connected=connected, inventory=inventory)


@pytest.mark.parametrize(
    ("args", "call", "output"),
    [
        (["tap", "1", "2"], ("tap", (1, 2), {}), "Tapped (1, 2)"),
        (
            ["long-press", "1", "2"],
            ("swipe", (1, 2, 1, 2), {"duration_ms": 1000}),
            "Long pressed (1, 2)",
        ),
        (["press", "HOME"], ("press_button", ("home",), {}), "Pressed home"),
        (
            ["swipe", "1", "2", "3", "4", "--duration", "0.5"],
            ("swipe", (1, 2, 3, 4), {"duration_ms": 500}),
            "Swiped (1, 2) -> (3, 4)",
        ),
        (
            ["type", "private text", "--clear"],
            (
                "input_text",
                ("private text",),
                {"clear": True, "humanize": False, "wpm": 0},
            ),
            "Typed text",
        ),
    ],
)
def test_input_command_trace_and_acknowledgement(
    factory: SimpleNamespace,
    args: list[str],
    call: tuple[str, tuple[object, ...], dict[str, object]],
    output: str,
) -> None:
    result = CliRunner().invoke(device, ["input", *args, "serial", "--android"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert factory.driver.calls == [call]
    assert result.stdout == f"✓ serial: {output}\n"
    assert result.stderr == ""


@pytest.mark.parametrize("supports_swipe", [False, True])
def test_long_press_follows_swipe_capability(
    factory: SimpleNamespace, supports_swipe: bool
) -> None:
    if not supports_swipe:
        factory.driver.supported.discard("swipe")
    result = CliRunner().invoke(
        device, ["input", "long-press", "1", "2", "http://phone", "--ios"]
    )
    assert len(factory.connected) == 1
    if supports_swipe:
        assert result.exit_code == 0, result.output
        assert factory.driver.calls == [("swipe", (1, 2, 1, 2), {"duration_ms": 1000})]
    else:
        assert result.exit_code == 1
        assert result.stderr.startswith("Error: 'swipe' is not supported")
        assert factory.driver.calls == []


def test_tap_prompts_after_connecting_and_hides_url_secrets(factory, monkeypatch):
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)

    async def prompt(label):
        assert len(factory.connected) == 1
        return {"X coordinate": "0", "Y coordinate": "12"}[label]

    monkeypatch.setattr(pickers, "text_prompt_async", prompt)
    result = CliRunner().invoke(
        device,
        ["input", "tap", "--ios", "--device", "https://user:secret@phone.test/path"],
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == "✓ https://phone.test: Tapped (0, 12)\n"
    assert factory.driver.calls == [("tap", (0, 12), {})]


def test_clipboard_group_help_does_not_limit_clipboard_to_cloud() -> None:
    result = CliRunner().invoke(device, ["input", "clipboard", "--help"])
    assert result.exit_code == 0
    assert "clipboard text" in result.stdout
    assert "cloud device" not in result.stdout


@pytest.mark.parametrize("verb", ["get", "set"])
@pytest.mark.parametrize("target", ["cloud", "portal"])
def test_clipboard_trace_and_output(
    factory: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, verb: str, target: str
) -> None:
    monkeypatch.setattr(
        cloud_transport.LoginStore, "resolve_api_key", lambda self: "test-key"
    )
    factory.driver.supported.update({"get_clipboard", "set_clipboard"})
    factory.driver.clipboard = "clipboard content"
    args = ["clipboard", verb, *(["private text"] if verb == "set" else [])]
    device_args = [CLOUD_ID] if target == "cloud" else ["http://portal", "--android"]
    result = CliRunner().invoke(device, ["input", *args, *device_args])
    assert result.exit_code == 0, (result.output, result.exception)
    if verb == "get":
        assert factory.driver.calls == [("get_clipboard", (), {})]
        assert result.stdout == "clipboard content\n"
    else:
        assert factory.driver.calls == [("set_clipboard", ("private text",), {})]
        assert result.stdout == f"✓ Clipboard set on {device_args[0]}\n"


@pytest.mark.parametrize("verb", ["get", "set"])
def test_unsupported_portal_clipboard_is_a_clean_error(factory, verb) -> None:
    args = ["clipboard", verb, *(["private text"] if verb == "set" else [])]
    result = CliRunner().invoke(device, ["input", *args, "http://portal", "--android"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.startswith(f"Error: '{verb}_clipboard' is not supported")
    assert factory.driver.calls == []


def test_unsupported_clipboard_set_does_not_prompt(factory, monkeypatch) -> None:
    monkeypatch.setattr(pickers, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value="text")
    monkeypatch.setattr(pickers, "text_prompt_async", prompt)
    result = CliRunner().invoke(
        device, ["input", "clipboard", "set", "--device", "serial"]
    )
    assert result.exit_code == 1
    assert result.stderr.startswith("Error: 'set_clipboard' is not supported")
    prompt.assert_not_awaited()


def test_screenshot_saves_bytes_and_prints_path(
    factory: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    factory.driver.screenshot_bytes = b"fake PNG bytes"
    result = CliRunner().invoke(device, ["screen", "screenshot", "serial"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert result.stderr == ""
    path = Path(result.stdout.rstrip("\n"))
    assert path.parent == tmp_path
    assert path.name.startswith("mobilerun_") and path.suffix == ".png"
    assert path.read_bytes() == b"fake PNG bytes"
    assert factory.driver.calls == [("screenshot", (), {"hide_overlay": True})]


@pytest.mark.parametrize("raw", [False, True])
def test_ui_keeps_indexed_bounds_and_raw_indentation(
    factory: SimpleNamespace, raw: bool
) -> None:
    result = CliRunner().invoke(
        device, ["screen", "ui", "serial", *(["--raw"] if raw else [])]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    tree = [
        "**Current Phone State:**",
        "• **App:** example.app",
        "• **Keyboard:** Hidden",
        "• **Focused Element:** ''",
        "",
        "Current Clickable UI elements:",
        "'index. className: resourceId; checkedState, text - bounds(x1,y1,x2,y2)':",
        '1. EditText: "EditText" - (10,20,30,40)',
    ]
    assert result.stdout == "\n".join(
        [
            *(line if raw else f"  {line}" for line in tree),
            "",
            "Phone state: {'packageName': 'example.app'}",
            "",
        ]
    )
    assert factory.driver.calls == [("get_ui_tree", (), {"filter": False})]


@pytest.mark.parametrize(
    ("platform", "package", "app", "raw_tree", "expected"),
    [
        pytest.param(
            "ios",
            "com.apple.springboard",
            "12:34",
            "Home screen icons",
            {"currentApp": "Home Screen", "packageName": "com.apple.springboard"},
            id="ios-home-clock",
        ),
        pytest.param(
            "ios",
            None,
            "12:34",
            "Home screen icons",
            {"currentApp": "Home Screen", "packageName": "com.apple.springboard"},
            id="ios-home-marker-only",
        ),
        pytest.param(
            "ios",
            "com.apple.springboard",
            None,
            "",
            {"currentApp": "Home Screen", "packageName": "com.apple.springboard"},
            id="ios-home-package-only",
        ),
        pytest.param(
            "ios",
            "com.apple.Preferences",
            "Settings",
            "",
            {"currentApp": "Settings", "packageName": "com.apple.Preferences"},
            id="ios-in-app",
        ),
        pytest.param(
            "android",
            "example.app",
            "12:34",
            "",
            {"currentApp": "12:34", "packageName": "example.app"},
            id="android",
        ),
    ],
)
def test_ui_renders_foreground_app_footer(
    factory: SimpleNamespace,
    platform: str,
    package: str | None,
    app: str | None,
    raw_tree: str,
    expected: dict[str, str],
) -> None:
    factory.driver.platform = platform
    if platform == "ios":
        factory.driver.observation_format = "ios-legacy"
    factory.driver.ui_tree = {
        "a11y_tree": [],
        "raw_a11y_tree": raw_tree,
        "phone_state": {"packageName": package, "currentApp": app},
    }
    target = "http://phone" if platform == "ios" else "serial"
    result = CliRunner().invoke(device, ["screen", "ui", target, f"--{platform}"])
    assert result.exit_code == 0, (result.output, result.exception)
    footer = result.stdout.splitlines()[-1]
    assert footer.startswith("Phone state: ")
    assert literal_eval(footer.removeprefix("Phone state: ")) == expected


def test_ui_retains_visual_remote_screenshot_only_output(
    factory: SimpleNamespace,
) -> None:
    factory.driver.supported = {"screenshot"}
    result = CliRunner().invoke(
        device, ["screen", "ui", "http://remote", "--remote", "--raw"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "The screenshot shown to the model is 1x1" in result.stdout
    assert result.stdout.endswith(
        "\nPhone state: {'observationMode': 'screenshot_only', 'accessibilityTree': False}\n"
    )
    assert factory.driver.calls == [("screenshot", (), {"hide_overlay": False})]


def test_disconnected_screenshot_sanitizes_error(factory: SimpleNamespace) -> None:
    factory.driver.failures["screenshot"] = DeviceDisconnectedError("private URL")
    result = CliRunner().invoke(device, ["screen", "screenshot", "serial"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == "Error: Device disconnected. Reconnect before retrying.\n"
    assert factory.driver.calls == [("screenshot", (), {"hide_overlay": True})]


def test_missing_required_target_does_not_connect(factory: SimpleNamespace) -> None:
    result = CliRunner().invoke(device, ["input", "tap", "1", "2"])
    assert result.exit_code == 2
    assert "--device" in result.stderr
    assert result.stdout == ""
    assert factory.connected == []
    factory.inventory.assert_not_awaited()
