"""Screen projection exercises core's native provider over an injected driver."""

from io import BytesIO
from typing import Any, cast

import pytest
from mobilerun_core import HitlDenied, StaleElement
from PIL import Image

from mobilerun.core.screen import ScreenOptions, ScreenProvider
from mobilerun.utils.redaction import Redactor
from tests.support.devices import FakeDriver, fake_device

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def bounds(left: int, top: int, right: int, bottom: int) -> dict[str, int]:
    return dict(left=left, top=top, right=right, bottom=bottom)


@pytest.fixture
def settings_tree() -> dict:
    # Ported from _combined_data in tests/unit/core/devices/test_state.py.
    return {
        "a11y_tree": {
            "boundsInScreen": bounds(0, 0, 1080, 2400),
            "className": "android.widget.FrameLayout",
            "text": "root",
            "children": [
                {
                    "boundsInScreen": bounds(221, 409, 600, 460),
                    "className": "android.widget.TextView",
                    "text": "Services & preferences",
                    "children": [],
                }
            ],
        },
        "device_context": {"screen_bounds": {"width": 1080, "height": 2400}},
        "phone_state": {
            "currentApp": "Settings",
            "packageName": "com.android.settings",
        },
    }


# Captured from the old formatter against the fixture above. Do not import it.
SETTINGS_PROMPT = """**Current Phone State:**
• **App:** Settings (com.android.settings)
• **Keyboard:** Hidden
• **Focused Element:** ''

Current Clickable UI elements:
'index. className: resourceId; checkedState, text - bounds(x1,y1,x2,y2)':
1. FrameLayout: "root" - (0,0,1080,2400)
2. TextView: "Services & preferences" - (221,409,600,460)"""


def png(size: tuple[int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return buffer.getvalue()


async def test_indexed_text_matches_old_formatter(settings_tree: dict) -> None:
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        assert (
            await ScreenProvider(device).observe()
        ).ui.formatted_text == SETTINGS_PROMPT


async def test_fingerprint_includes_native_element_pruned_from_prompt(
    settings_tree: dict,
) -> None:
    settings_tree["a11y_tree"]["children"].append(
        {
            "className": "android.widget.Button",
            "resourceId": "settings:hidden",
            "boundsInScreen": bounds(0, 0, 1, 1),
        }
    )
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        state = await ScreenProvider(
            device, options=ScreenOptions(detail="concise")
        ).observe()

    assert "settings:hidden" not in state.ui.formatted_text
    assert state.fingerprint is not None
    assert "id:settings:hidden" in state.fingerprint.elements


async def test_projection_keeps_native_flags_and_exact_focus(
    settings_tree: dict,
) -> None:
    first = settings_tree["a11y_tree"]["children"][0]
    first.update(
        className="android.widget.EditText",
        isClickable=False,
        isEnabled=False,
        isVisibleToUser=False,
    )
    settings_tree["a11y_tree"]["children"].append(
        {
            **first,
            "boundsInScreen": bounds(221, 509, 600, 560),
            "isFocused": True,
            "isEditable": True,
            "isEnabled": True,
            "isVisibleToUser": True,
            "isClickable": None,
        }
    )
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        state = await ScreenProvider(
            device, options=ScreenOptions(normalized=True)
        ).observe()
    first_row, focused_row = state.ui.elements[1:]
    assert (first_row.clickable, first_row.enabled, first_row.visible) == (
        False,
        False,
        False,
    )
    assert (focused_row.clickable, focused_row.enabled, focused_row.visible) == (
        None,
        True,
        True,
    )
    assert state.ui.focused_index == 3
    assert state.ui.geometry.project_bounds(focused_row.bounds) == (204, 212, 555, 233)


async def test_opaque_screen_geometry_is_available_but_not_serialized(
    settings_tree: dict,
) -> None:
    settings_tree["a11y_tree"]["children"][0]["text"] = "opaque fixture value"
    redactor = Redactor()
    redactor.mark_sensitive()
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        state = await ScreenProvider(device, redactor=redactor).observe()
    assert state.ui.element(2).bounds == (221, 409, 600, 460)
    assert state.ui.geometry.to_device(220, 409) == (220, 409)
    assert "opaque fixture value" not in state.ui.formatted_text
    assert state.ui.model_dump()["elements"] == ()
    assert state.ui.model_dump()["geometry"]["input_size"] is None


async def test_numeric_secret_does_not_round_trip_through_typed_bounds(
    settings_tree: dict,
) -> None:
    settings_tree["a11y_tree"]["children"][0]["boundsInScreen"] = bounds(
        221, 1234, 600, 1400
    )
    redactor = Redactor()
    redactor.remember_codes("1234")
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        state = await ScreenProvider(device, redactor=redactor).observe()
    assert state.element(2).bounds == (221, 1234, 600, 1400)
    assert state.ui.element(2).bounds is None
    assert "1234" not in state.ui.model_dump_json()


async def test_legacy_ios_formats_core_nodes_in_actionable_order() -> None:
    # Structured equivalent of RAW_A11Y in tests/unit/core/devices/test_state.py.
    class LegacyDriver(FakeDriver):
        observation_format = "ios-legacy"

    driver = LegacyDriver(
        platform="ios",
        ui_tree={
            "device_context": {"screen_bounds": {"width": 440, "height": 956}},
            "a11y_tree": [
                {
                    "className": "Window (Main)",
                    "boundsInScreen": bounds(0, 0, 440, 956),
                },
                {
                    "className": "Cell",
                    "contentDescription": "General",
                    "boundsInScreen": bounds(20, 200, 420, 244),
                },
                {
                    "className": "StaticText",
                    "contentDescription": "Settings",
                    "boundsInScreen": bounds(20, 119, 153, 160),
                },
            ],
        },
    )
    async with fake_device(driver=driver, platform="ios") as device:
        state = await ScreenProvider(device).observe()
    assert state.ui.formatted_text == (
        "Current UI elements:\n'index. className: text - bounds(x1,y1,x2,y2)':\n"
        "0. Cell: General - (20,200,420,244)\n"
        "1. StaticText: Settings - (20,119,153,160)"
    )
    assert state.element(0).label == "General"


async def test_filters_reindex_the_remaining_native_targets(
    settings_tree: dict,
) -> None:
    # The mixed-filter fixture used a five-pixel-wide item and a Gboard node.
    settings_tree["a11y_tree"]["children"][:0] = [
        {"text": "thin", "boundsInScreen": bounds(10, 10, 15, 30)},
        {
            "text": "keyboard",
            "resourceId": "com.google.android.inputmethod.latin:id/keyboard",
            "boundsInScreen": bounds(10, 100, 200, 200),
        },
    ]
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        concise = await ScreenProvider(
            device, options=ScreenOptions(detail="concise")
        ).observe()
        detailed = await ScreenProvider(device).observe()
        assert (
            'keyboard"' in concise.ui.formatted_text
            and '"thin"' not in concise.ui.formatted_text
        )
        assert (
            '"thin"' in detailed.ui.formatted_text
            and 'keyboard"' not in detailed.ui.formatted_text
        )
        assert concise.element(2).node_id == (0, 1)
        assert detailed.element(2).node_id == (0, 0)
        assert concise.element(3).node_id == detailed.element(3).node_id == (0, 2)


async def test_index_dispatches_once_through_core(settings_tree: dict) -> None:
    driver = FakeDriver(ui_tree=settings_tree)
    async with fake_device(driver=driver, hitl_gate=lambda *_: True) as device:
        view = ScreenProvider(device)
        state = await view.observe()
        await device.tap_element(state.element(2))
    assert [call for call in driver.calls if call[0] == "tap"] == [
        ("tap", (410, 434), {})
    ]


async def test_stale_index_surfaces_core_error(settings_tree: dict) -> None:
    driver = FakeDriver(ui_tree=settings_tree)
    async with fake_device(driver=driver, hitl_gate=lambda *_: True) as device:
        view = ScreenProvider(device)
        previous = await view.observe()
        cast(dict[str, Any], driver.ui_tree["a11y_tree"])["children"][0][
            "boundsInScreen"
        ] = bounds(230, 409, 609, 460)
        await view.observe()
        with pytest.raises(StaleElement):
            await device.tap_element(previous.element(2))
    assert not any(name == "tap" for name, *_ in driver.calls)


async def test_denied_index_never_falls_back_to_direct_tap(settings_tree: dict) -> None:
    driver = FakeDriver(ui_tree=settings_tree)
    async with fake_device(driver=driver) as device:
        view = ScreenProvider(device)
        state = await view.observe()
        with pytest.raises(HitlDenied):
            await device.tap_element(state.element(2))
    assert not any(name == "tap" for name, *_ in driver.calls)


async def test_normalized_point_round_trip_and_edges(settings_tree: dict) -> None:
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        state = await ScreenProvider(
            device, options=ScreenOptions(normalized=True)
        ).observe()
        assert state.ui.geometry.to_device(250, 750) == (270, 1800)
        assert state.ui.geometry.from_device(270, 1800) == (250, 750)
        assert state.ui.geometry.to_device(*state.ui.geometry.from_device(59, 123)) == (
            59,
            123,
        )
        assert state.ui.geometry.to_device(1000, 1000) == (1079, 2399)
        assert "(normalized [0-1000])" in state.ui.formatted_text
        with pytest.raises(ValueError):
            state.ui.geometry.to_device(1001, 0)


async def test_screenshot_size_matches_model_coordinate_space(
    settings_tree: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOBILERUN_MODEL_SCREENSHOT_MAX_SIDE", "500")
    driver = FakeDriver(ui_tree=settings_tree, screenshot_bytes=png((1000, 2000)))
    async with fake_device(driver=driver) as device:
        state = await ScreenProvider(device).observe(screenshot=True)
    assert state.screenshot is not None
    with Image.open(BytesIO(state.screenshot)) as image:
        assert image.size == (250, 500)
    assert state.ui.geometry.to_device(125, 250) == (540, 1200)
    assert state.ui.geometry.from_device(540, 1200) == (125, 250)
    assert [name for name, *_ in driver.calls].count("screenshot") == 1


async def test_known_code_is_redacted_without_changing_target(
    settings_tree: dict,
) -> None:
    settings_tree["a11y_tree"]["children"][0]["text"] = "Enter 482 913"
    settings_tree["phone_state"]["focusedElement"] = {"text": "482913"}
    redactor = Redactor()
    redactor.remember_codes("482913")
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        state = await ScreenProvider(device, redactor=redactor).observe()
    assert '"Enter ***"' in state.ui.formatted_text
    assert state.ui.focused_text == "***"
    assert state.element(2).text == "Enter 482 913"
    assert "482" not in str(state.to_json_data())
    assert "482913" not in repr(state) and "482 913" not in repr(state)
    assert state.fingerprint is not None
    assert state.fingerprint.app == "com.android.settings"
    redactor.mark_sensitive()
    assert state.fingerprint is None
    assert state.to_json_data()["ui"] == "***"


async def test_filtered_secure_node_does_not_expose_duplicates(
    settings_tree: dict,
) -> None:
    children = settings_tree["a11y_tree"]["children"]
    children[0]["text"] = "duplicate sample password"
    children.append(
        {
            "className": "android.widget.EditText",
            "inputType": 0x81,
            "text": "sample password",
            "boundsInScreen": bounds(0, 0, 1, 1),
        }
    )
    settings_tree["phone_state"]["focusedElement"] = {"text": "sample password"}
    async with fake_device(driver=FakeDriver(ui_tree=settings_tree)) as device:
        view = ScreenProvider(device, options=ScreenOptions(detail="concise"))
        state = await view.observe()
    assert "sample password" not in state.ui.formatted_text
    assert "sample password" not in str(state.to_json_data())
    assert state.ui.focused_text == "***"
    assert state.fingerprint is None


@pytest.mark.parametrize(
    ("payload", "expected", "unexpected"),
    [
        ({"a11y_tree": []}, "No UI elements found", "Screenshot-only mode"),
        ({}, "Screenshot-only mode", "No UI elements found"),
    ],
    ids=["empty-tree", "tree-unavailable"],
)
async def test_ios_prompt_distinguishes_empty_from_unavailable_tree(
    payload: dict, expected: str, unexpected: str
) -> None:
    driver = FakeDriver(platform="ios", ui_tree=payload)
    driver.observation_format = "ios-legacy"
    async with fake_device(driver=driver, platform="ios") as device:
        state = await ScreenProvider(device).observe(screenshot=False)
    assert state.ui.elements == ()
    assert expected in state.ui.formatted_text
    assert unexpected not in state.ui.formatted_text


async def test_screenshot_only_read_yields_an_image_without_indices() -> None:
    driver = FakeDriver(
        supported={"screenshot", "tap"}, screenshot_bytes=png((80, 120))
    )
    async with fake_device(driver=driver) as device:
        state = await ScreenProvider(device).observe()
    assert state.ui.elements == ()
    assert state.screenshot is not None
    assert "Screenshot-only mode is active" in state.ui.formatted_text
    assert state.ui.geometry.to_device(40, 60) == (40, 60)
    with pytest.raises(ValueError, match="index 1"):
        state.element(1)
    assert [name for name, *_ in driver.calls] == ["screenshot"]


async def test_latest_state_updates_only_after_success(settings_tree: dict) -> None:
    driver = FakeDriver(ui_tree=settings_tree)
    async with fake_device(driver=driver) as device:
        view = ScreenProvider(device)
        native = device.state_provider
        assert view.current is None
        first = await view.observe()
        cast(dict[str, Any], driver.ui_tree["a11y_tree"])["children"][0][
            "text"
        ] = "Network"
        second = await view.observe()
        assert first is not second and view.current is second
        assert (
            '"Network"' in second.ui.formatted_text
            and '"Network"' not in first.ui.formatted_text
        )
        driver.failures["get_ui_tree"] = RuntimeError("read failed")
        with pytest.raises(RuntimeError, match="read failed"):
            await view.observe()
        assert view.current is second
        assert device.state_provider is native
    assert [name for name, *_ in driver.calls] == ["get_ui_tree"] * 3
