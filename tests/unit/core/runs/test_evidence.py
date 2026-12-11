import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from mobilerun.core.credentials import DictCredentials
from mobilerun.core.runs import ScreenRecording, observation_fingerprint
from mobilerun.core.runs.evidence import ScreenSample
from mobilerun.core.screen import ScreenProvider
from mobilerun.macro import build_macro, load_macro
from mobilerun.macro.player import MacroPlayer
from tests.support.devices import FakeDriver, fake_device


@pytest.mark.anyio
@pytest.mark.parametrize("failed_read", ["get_ui_tree", "screenshot"])
async def test_capture_requires_tree_for_masked_pixels(tmp_path, failed_read):
    driver = FakeDriver(failures={failed_read: RuntimeError("read failed")})
    async with fake_device(driver=driver) as device:
        sample = await ScreenSample.capture(device, mask=True)

    files = sample.save(tmp_path, 1, "before")
    expected_files = set() if failed_read == "get_ui_tree" else {"json"}
    assert set(files) == expected_files


@pytest.mark.anyio
@pytest.mark.parametrize("app", ["example.app", None, "example.private", "example.***"])
async def test_prompt_and_replay_share_fingerprint(app: str | None) -> None:
    driver = FakeDriver(ui_tree={"phone_state": {"packageName": app}, "a11y_tree": []})
    async with fake_device(driver=driver) as device:
        prompt = (await ScreenProvider(device).observe()).fingerprint
        observation = await device.observe(screenshot=False)
        replay = observation_fingerprint(observation)
    assert prompt == replay
    assert (prompt.app if prompt else None) == app


@pytest.mark.anyio
async def test_replay_guards_mask_password_and_vault_values_in_fingerprint():
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(
        text="private-password", resourceId="field-private-password", isPassword=True
    )
    driver.ui_tree["a11y_tree"].append(
        {"className": "TextView", "resourceId": "with-vault-value"}
    )
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": "vault-value"})
        guard = await MacroPlayer(phone, extensions=[vault]).get_current_fingerprint()
    assert guard is not None
    assert guard.elements == ("id:***",)


@pytest.mark.anyio
@pytest.mark.parametrize("mask", [False, True], ids=["raw-evidence", "masked-evidence"])
async def test_recorded_guards_match_replay_without_persisting_secret_ids(
    tmp_path, monkeypatch, mask
):
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(
        text="private-password", resourceId="field-private-password", isPassword=True
    )
    driver.ui_tree["a11y_tree"].append(
        {"className": "TextView", "resourceId": "with-vault-value"}
    )
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": "vault-value"})
        async with ScreenRecording(
            phone, runs_dir=tmp_path, extensions=[vault], mask=mask
        ) as rec:
            await phone.tap(50, 60)
            rec.finish("succeeded")

        steps_path = rec.run_dir / "steps.jsonl"
        macro = build_macro(steps_path, "secret-id")
        player = MacroPlayer(phone, extensions=[vault], state_timeout=0)
        assert await player.replay_macro(load_macro(macro))

    for path in (steps_path, macro):
        content = path.read_text()
        assert "private-password" not in content
        assert "vault-value" not in content
    assert [call for call in driver.calls if call[0] == "tap"] == [
        ("tap", (50, 60), {})
    ] * 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "marker",
    [
        {"inputType": 129},
        {"inputType": 0x91},
        {"inputType": "0xe1"},
        {"inputType": 0x1012},
        {"isPassword": True},
    ],
    ids=["text", "visible", "web", "number", "flag"],
)
async def test_recording_masks_password_and_its_visible_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker: dict[str, object],
) -> None:
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    canary = "synthetic-password-canary"
    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"][0].update(text=canary, **marker)
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": f"Copy: {canary}",
            "boundsInScreen": {"left": 30, "top": 40, "right": 70, "bottom": 75},
        }
    )

    async with fake_device(driver=driver) as phone:
        observation = await phone.observe(screenshot=False)
        async with ScreenRecording(phone, runs_dir=tmp_path, mask=True) as rec:
            await phone.tap(50, 60)

    (row,) = [
        json.loads(line)
        for line in (rec.run_dir / "steps.jsonl").read_text().splitlines()
    ]
    assert row["action"] == "tap"
    for phase in ("before", "after"):
        state = (rec.run_dir / f"screens/1.{phase}.json").read_text()
        assert canary not in state and "***" in state
        assert row[phase] is not None
        assert "inputType" not in state and "a11y_tree" not in state
        with Image.open(rec.run_dir / f"screens/1.{phase}.png") as pixels:
            assert pixels.getpixel((15, 25)) == pixels.getpixel((40, 50)) == (0, 0, 0)
    assert observation_fingerprint(observation) is not None
