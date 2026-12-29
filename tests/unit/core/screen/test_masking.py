from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import pytest
from mobilerun_core import (
    Credentials,
    Element,
    FocusEvidence,
    Observation,
    ScreenGeometry,
    Secret,
)
from mobilerun_core.domains import DictCredentials, FileCredential, FileCredentials
from mobilerun_sdk.sdk import AsyncCredential
from PIL import Image

from mobilerun.core.operator import Operator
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
            phone, resources=[DictCredentials({"login": "secret-value"})], mask=True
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
            phone, resources=[DictCredentials({"login": "vault-value"})], mask=mask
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
        vault = DictCredentials({"login": "secret-value"})
        operator = Operator(tools=[await vault.get("/login")])
        operator.preflight(phone)
        async with ScreenRecording(
            phone,
            runs_dir=tmp_path,
            resources=operator._resources,
            extensions=operator.extensions,
            mask=True,
        ) as rec:
            assert rec.resources == operator._resources
            (tool,) = operator.tools()
            await tool.invoke({"id": "/login", "field": "password"})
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
            phone, runs_dir=tmp_path, resources=[vault], mask=True
        ) as rec:
            await phone.tap(50, 50)
    assert any(call[0] == "tap" for call in driver.calls)
    assert "***" in (rec.run_dir / "screens" / "1.before.json").read_text()
    assert not list((rec.run_dir / "screens").glob("*.png"))


@pytest.mark.anyio
@pytest.mark.parametrize("capture", [ScreenProvider, ScreenRecording])
@pytest.mark.parametrize(
    "wrapped", [False, pytest.param(True, marks=pytest.mark.functions)]
)
async def test_masking_refuses_file_credential_before_capture(
    capture, wrapped, tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock

    from mobilerun_core.domains import FileCredential

    file = FileCredential(tmp_path / "private.yaml", "app", "login", ["password"])
    read = AsyncMock(side_effect=AssertionError("Masking must not fetch a field"))
    monkeypatch.setattr(file, "_read_value", read)
    held = await DictCredentials({"held": "synthetic-value"}).get("/held")
    selected = file
    if wrapped:
        from mobilerun_functions._internal.bindings import bind
        from mobilerun_functions._internal.common import LoopOwner

        selected = bind(file, LoopOwner())
    resources = [held, selected]
    async with fake_device() as phone:
        observe = AsyncMock()
        monkeypatch.setattr(phone, "observe", observe)
        runs = tmp_path / "runs"
        options = {"runs_dir": runs} if capture is ScreenRecording else {}
        with pytest.raises(ValueError, match="DictCredentials") as error:
            capture(phone, resources=resources, mask=True, **options)
        assert "private.yaml" not in str(error.value)
        observe.assert_not_awaited()
        read.assert_not_awaited()
        assert not runs.exists()


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["file", "held", "cloud"])
async def test_screen_and_recorder_preserve_supported_masking_modes(
    kind, tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock

    from mobilerun_core.domains import FileCredential
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.sdk import AsyncCredential

    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    client = AsyncMock(spec=AsyncMobilerun)
    if kind == "file":
        credential = FileCredential(
            tmp_path / "missing.yaml", "app", "login", ["password"]
        )
    elif kind == "cloud":
        credential = AsyncCredential(client, "app", "login")
    else:
        credential = await DictCredentials({"login": "held-fixture"}).get("/login")
    mask = kind == "held"
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(
        text="held-fixture", isPassword=kind != "held"
    )
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(
            phone, resources=[credential], mask=mask
        ).observe()
        async with ScreenRecording(
            phone, resources=[credential], mask=mask, runs_dir=tmp_path
        ) as recorder:
            await phone.tap(50, 50)
    evidence = (recorder.run_dir / "screens" / "1.before.json").read_text()
    for output in (snapshot.ui.formatted_text, evidence):
        assert ("held-fixture" in output) is (not mask)
        if mask:
            assert "***" in output
    assert not client.mock_calls


@pytest.mark.anyio
@pytest.mark.parametrize("mask", [True, False])
async def test_two_selected_credentials(mask):

    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "old-canary"
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "new-canary",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    async with fake_device(driver=driver) as phone:
        snapshot = await ScreenProvider(
            phone,
            resources=[
                await DictCredentials({"login": "old-canary"}).get("/login"),
                await DictCredentials({"key": "new-canary"}).get("/key"),
            ],
            mask=mask,
        ).observe()
    for value in ("old-canary", "new-canary"):
        assert (value in snapshot.ui.formatted_text) is not mask


@pytest.mark.parametrize("capture", [ScreenProvider, ScreenRecording])
@pytest.mark.parametrize(
    "resource",
    [
        FileCredentials(Path("private.yaml")),
        FileCredentials(Path("private.yaml")).list,
        FileCredential(Path("private.yaml"), "app", "login", ["password"]),
        Credentials(client=object()),
        Credentials(client=object()).get,
        AsyncCredential(None, "app", "login"),
        AsyncCredential(None, "app", "login").update,
    ],
    ids=[
        "file",
        "file-method",
        "file-login",
        "cloud",
        "cloud-method",
        "login",
        "login-method",
    ],
)
def test_masking_refuses_unheld_credentials_before_capture(capture, resource):
    driver = FakeDriver()
    with pytest.raises(ValueError, match="DictCredentials"):
        capture(fake_device(driver=driver), resources=[resource], mask=True)
    assert driver.calls == []


@pytest.mark.anyio
async def test_masking_accepts_empty_in_memory_collection():
    async with fake_device() as phone:
        snapshot = await ScreenProvider(
            phone, resources=[DictCredentials({})], mask=True
        ).observe()
        assert snapshot.ui.formatted_text


@pytest.mark.anyio
async def test_borrowed_masked_recorder_refuses_cloud_credential(tmp_path):
    from mobilerun.core.operator.recording import check_recorder

    async with fake_device() as phone:
        async with ScreenRecording(phone, runs_dir=tmp_path, mask=True) as recorder:
            with pytest.raises(ValueError, match="DictCredentials"):
                check_recorder(phone, recorder, [AsyncCredential(None, "app", "login")])


@pytest.mark.anyio
async def test_masked_recording_rejects_misplaced_credential():
    handle = await DictCredentials({"login": "fixture"}).get("/login")
    driver = FakeDriver()
    with pytest.raises(ValueError, match="resources"):
        ScreenRecording(fake_device(driver=driver), extensions=[handle], mask=True)
    assert driver.calls == []


@pytest.mark.anyio
async def test_masked_recording_requires_credential_resources():
    handle = await DictCredentials({"login": "fixture"}).get("/login")
    operator = Operator(tools=[handle])
    driver = FakeDriver()
    with pytest.raises(ValueError, match="resources"):
        ScreenRecording(
            fake_device(driver=driver), extensions=operator.extensions, mask=True
        )
    assert driver.calls == []
