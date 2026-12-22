from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO

import pytest
from mobilerun_core import Element, FocusEvidence, Observation, ScreenGeometry, Secret
from mobilerun_core.models.credentials import CredentialEntry
from PIL import Image

from mobilerun.core.credentials import DictCredentials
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
            phone, resources=[DictCredentials({"login": "secret-value"})], mask=True
        ).observe(screenshot=True)
    assert "secret-value" not in snapshot.ui.formatted_text
    assert "***" in snapshot.ui.formatted_text
    screenshot = snapshot.render_screenshot(size=(200, 400), normalized=True)
    assert screenshot is not None
    with Image.open(BytesIO(screenshot)) as masked:
        assert masked.convert("RGB").getpixel((30, 50)) == (0, 0, 0)
        assert masked.convert("RGB").getpixel((1, 1)) == (255, 255, 255)


@pytest.mark.anyio
async def test_screen_masks_every_field_from_entry_metadata():
    class CredentialsWithEntries(DictCredentials):
        @property
        def entries(self):
            return (
                CredentialEntry(
                    "login", ("username", "password"), None, package_name="package"
                ),
            )

    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "account-name"
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "account-password",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    credentials = CredentialsWithEntries(
        {
            "package": {
                "login": {"username": "account-name", "password": "account-password"}
            }
        }
    )
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(
            phone, resources=[credentials], mask=True
        ).observe()
    assert [row.label for row in snapshot.ui.elements] == ["***", "***"]


@pytest.mark.anyio
async def test_screen_masks_same_name_across_scoped_and_unscoped_credentials():
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "unscoped-value"
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "scoped-value",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    credentials = DictCredentials(
        {
            None: {"login": {"password": "unscoped-value"}},
            "package": {"login": {"password": "scoped-value"}},
        }
    )
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(
            phone, resources=[credentials], mask=True
        ).observe()
    assert [row.label for row in snapshot.ui.elements] == ["***", "***"]


@pytest.mark.anyio
async def test_screen_warns_when_field_metadata_is_unavailable(caplog, monkeypatch):
    import logging

    monkeypatch.setattr(logging.getLogger("mobilerun"), "propagate", True)

    class CredentialsWithoutEntries(DictCredentials):
        entries = None

    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "private-default"
    credentials = CredentialsWithoutEntries({"login": "private-default"})
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(
            phone, resources=[credentials], mask=True
        ).observe()
    assert "private-default" not in snapshot.ui.formatted_text
    assert "other fields" in caplog.text
    assert "private-default" not in caplog.text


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
            phone, resources=[DictCredentials({"login": "vault-value"})], mask=mask
        ).observe(screenshot=True)
    if mask:
        assert "private" not in snapshot.ui.formatted_text
        assert "vault-value" not in snapshot.ui.formatted_text
        assert [row.label for row in snapshot.ui.elements] == ["***", "***"]
    else:
        assert "vault-value" in snapshot.ui.formatted_text
        assert_unmasked_pixel(snapshot, driver)


@pytest.mark.anyio
async def test_masked_password_remains_a_native_action_target():
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(text="private", isPassword=True)

    async with fake_device(driver=driver) as phone:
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
    assert_unmasked_pixel(snapshot, driver)


def assert_unmasked_pixel(snapshot, driver):
    with Image.open(BytesIO(driver.screenshot_bytes)) as original:
        screenshot = snapshot.render_screenshot(size=original.size, normalized=True)
        assert screenshot is not None
        with Image.open(BytesIO(screenshot)) as rendered:
            assert rendered.size == original.size
            assert (
                rendered.convert("RGBA").tobytes() == original.convert("RGBA").tobytes()
            )


@pytest.mark.anyio
async def test_masking_withholds_screenshot_without_tree():
    driver = FakeDriver(supported={"screenshot"})
    async with fake_device(driver=driver) as phone:
        assert (await ScreenProvider(phone).observe()).screenshot is not None
        assert (await ScreenProvider(phone, mask=True).observe()).screenshot is None
