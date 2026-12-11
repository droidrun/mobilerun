from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO

import pytest
from mobilerun_core import Element, FocusEvidence, Observation, ScreenGeometry, Secret
from PIL import Image

from mobilerun.core.credentials import DictCredentials
from mobilerun.core.runs import ScreenRecording
from mobilerun.core.screen import ScreenProvider
from mobilerun.utils.screen.masking import mask_observation
from tests.support.devices import FakeDriver, fake_device


def test_password_hint_does_not_mask_unrelated_label():
    password = Element(
        device_id="phone",
        observation_id="capture",
        node_id=(0,),
        parent_id=None,
        child_ids=(),
        text="secret-value",
        hint="Password",
        password=True,
    )
    label = Element(
        device_id="phone",
        observation_id="capture",
        node_id=(1,),
        parent_id=None,
        child_ids=(),
        text="Forgot Password?",
    )
    observation = Observation(
        timestamp=datetime.now(UTC),
        source_format="android",
        focused_app=None,
        focused_input=None,
        focus_evidence=FocusEvidence.UNKNOWN,
        elements=(password, label),
        geometry=ScreenGeometry(screenshot_size=None, input_size=None),
        screenshot=None,
        device_id="phone",
        observation_id="capture",
    )
    masked = mask_observation(observation, ())
    assert masked.elements[0].text == "***"
    assert masked.elements[1].text == "Forgot Password?"


def test_real_core_observation_masks_element_and_screenshot():
    image = BytesIO()
    Image.new("RGB", (40, 40), "white").save(image, format="PNG")
    element = Element(
        device_id="phone",
        observation_id="capture",
        node_id=(0,),
        parent_id=None,
        child_ids=(),
        text="secret-value",
        bounds=(5, 5, 10, 10),
    )
    if hasattr(element, "raw"):
        element = replace(element, raw={"text": "secret-value"})
    observation = Observation(
        timestamp=datetime.now(UTC),
        source_format="android",
        focused_app=None,
        focused_input=None,
        focus_evidence=FocusEvidence.UNKNOWN,
        elements=(element,),
        geometry=ScreenGeometry(screenshot_size=(40, 40), input_size=(20, 20)),
        screenshot=image.getvalue(),
        device_id="phone",
        observation_id="capture",
    )
    masked = mask_observation(observation, (Secret("secret-value"),))
    assert masked.elements[0].text == "***"
    assert getattr(masked.elements[0], "raw", None) is None
    assert element.text == "secret-value"
    with Image.open(BytesIO(masked.screenshot)) as screenshot:
        assert screenshot.getpixel((12, 12)) == (0, 0, 0)
        assert screenshot.getpixel((1, 1)) == (255, 255, 255)


def test_secret_focused_text_without_focused_node_drops_screenshot():
    observation = Observation(
        timestamp=datetime.now(UTC),
        source_format="android",
        focused_app=None,
        focused_input=None,
        focused_text="secret-value",
        focus_evidence=FocusEvidence.UNKNOWN,
        elements=(),
        geometry=ScreenGeometry(screenshot_size=(40, 40), input_size=(40, 40)),
        screenshot=b"unmasked-screenshot",
        device_id="phone",
        observation_id="capture",
    )
    masked = mask_observation(observation, (Secret("secret-value"),))
    assert masked.focused_text == "***"
    assert masked.screenshot is None


@pytest.mark.parametrize("case", ["inverted", "zero_extent", "invalid_png"])
def test_invalid_screen_evidence_drops_image_but_keeps_masked_tree(case):
    image = BytesIO()
    Image.new("RGB", (40, 40), "white").save(image, format="PNG")
    element = Element(
        device_id="phone",
        observation_id="capture",
        node_id=(0,),
        parent_id=None,
        child_ids=(),
        text="secret-value",
        bounds=(10, 5, 5, 10) if case == "inverted" else (5, 5, 10, 10),
    )
    observation = Observation(
        timestamp=datetime.now(UTC),
        source_format="android",
        focused_app=None,
        focused_input=None,
        focus_evidence=FocusEvidence.UNKNOWN,
        elements=(element,),
        geometry=ScreenGeometry(
            screenshot_size=(40, 40),
            input_size=(0, 20) if case == "zero_extent" else (20, 20),
        ),
        screenshot=b"invalid png" if case == "invalid_png" else image.getvalue(),
        device_id="phone",
        observation_id="capture",
    )
    masked = mask_observation(observation, (Secret("secret-value"),))
    assert masked.elements[0].text == "***"
    assert masked.screenshot is None


@pytest.mark.anyio
async def test_screen_masks_held_secret_and_pixels():
    image = BytesIO()
    Image.new("RGB", (200, 400), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"][0]["text"] = "secret-value"
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(
            phone, extensions=[DictCredentials({"login": "secret-value"})], mask=True
        ).observe(screenshot=True)
    assert "secret-value" not in snapshot.ui.formatted_text
    assert "***" in snapshot.ui.formatted_text
    with Image.open(BytesIO(snapshot._pixels)) as masked:
        assert masked.getpixel((30, 50)) == (0, 0, 0)
        assert masked.getpixel((1, 1)) == (255, 255, 255)


@pytest.mark.anyio
async def test_password_masked_without_credentials():
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(text="private", isPassword=True)
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(phone, mask=True).observe()
    assert "private" not in snapshot.ui.formatted_text
    assert "***" in snapshot.ui.formatted_text


@pytest.mark.anyio
@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("input_type, expected", [(0x81, True), (1, False)])
async def test_password_field_detection_does_not_depend_on_mask(
    mask, input_type, expected
):
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(text="private", inputType=input_type)
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(phone, mask=mask).observe()
    assert snapshot.has_password_fields is expected


@pytest.mark.anyio
@pytest.mark.parametrize("mask", [False, True])
async def test_screen_masks_password_and_vault_value_only_when_requested(mask):
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(text="private", isPassword=True)
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "vault-value",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(
            phone, extensions=[DictCredentials({"login": "vault-value"})], mask=mask
        ).observe(screenshot=True)
    if mask:
        assert "private" not in snapshot.ui.formatted_text
        assert "vault-value" not in snapshot.ui.formatted_text
        assert [row.label for row in snapshot.ui.elements] == ["***", "***"]
    else:
        assert "vault-value" in snapshot.ui.formatted_text
        assert snapshot._pixels == driver.screenshot_bytes


@pytest.mark.anyio
async def test_masked_password_remains_a_native_action_target():
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(text="private", isPassword=True)

    async def approve(action, args):
        return action == "device.tap_element"

    async with fake_device(driver=driver, hitl_gate=approve) as phone:
        snapshot = await ScreenProvider(phone, mask=True).observe()
        await phone.tap_element(snapshot.element(1))
    assert any(call[0] == "tap" for call in driver.calls)


@pytest.mark.anyio
async def test_unrelated_screen_unchanged():
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "ordinary"
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(phone).observe(screenshot=True)
    assert "ordinary" in snapshot.ui.formatted_text
    assert snapshot._pixels == driver.screenshot_bytes


@pytest.mark.anyio
async def test_masking_withholds_screenshot_without_tree():
    driver = FakeDriver(supported={"screenshot"})
    async with fake_device(driver=driver) as phone:
        assert (await ScreenProvider(phone).observe()).screenshot is not None
        assert (await ScreenProvider(phone, mask=True).observe()).screenshot is None


@pytest.mark.anyio
async def test_recording_masks_tree_and_screenshot(tmp_path, monkeypatch):
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"][0]["text"] = "secret-value"
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": "secret-value"}, device=phone)
        async with ScreenRecording(
            phone, runs_dir=tmp_path, extensions=[vault], mask=True
        ) as rec:
            await vault.type_secret("login")
    screens = rec.run_dir / "screens"
    assert rec.step_index == 1
    assert "secret-value" not in (screens / "1.before.json").read_text()
    assert "***" in (screens / "1.before.json").read_text()
    with Image.open(screens / "1.before.png") as masked:
        assert masked.getpixel((15, 25)) == (0, 0, 0)
        assert masked.getpixel((1, 1)) == (255, 255, 255)


@pytest.mark.anyio
async def test_bad_masked_screenshot_does_not_abort_recorded_action(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    driver = FakeDriver(screenshot_bytes=b"not a png")
    driver.ui_tree["a11y_tree"][0]["text"] = "secret-value"
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": "secret-value"})
        async with ScreenRecording(
            phone, runs_dir=tmp_path, extensions=[vault], mask=True
        ) as rec:
            await phone.tap(50, 50)
    assert any(call[0] == "tap" for call in driver.calls)
    assert "***" in (rec.run_dir / "screens" / "1.before.json").read_text()
    assert not list((rec.run_dir / "screens").glob("*.png"))
