import json
from pathlib import Path

import pytest

from mobilerun.core.runs import ScreenRecording, observation_fingerprint
from mobilerun.core.runs.evidence import ScreenSample
from mobilerun.core.screen import ScreenProvider
from tests.support.devices import FakeDriver, fake_device


@pytest.mark.anyio
@pytest.mark.parametrize("failed_read", ["get_ui_tree", "screenshot"])
async def test_capture_keeps_successful_channel_in_observation(tmp_path, failed_read):
    driver = FakeDriver(failures={failed_read: RuntimeError("read failed")})
    async with fake_device(driver=driver) as device:
        sample = await ScreenSample.capture(device)
        assert sample.observation is not None
        assert sample.observation.device_id == device.observation_device_id
        assert sample.observation.observation_id
        assert sample.observation.tree_present is (failed_read == "screenshot")
        expected_screenshot = (
            driver.screenshot_bytes if failed_read == "get_ui_tree" else None
        )
        assert sample.observation.screenshot == expected_screenshot

    files = sample.save(tmp_path, 1, "before")
    assert set(files) == ({"png"} if failed_read == "get_ui_tree" else {"json"})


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
@pytest.mark.parametrize(
    "marker",
    [
        {"inputType": 129},
        {"inputType": 0x91},
        {"inputType": "0xe1"},
        {"inputType": 0x1012},
        {"isPassword": True},
        {"inputType": 0x11},
    ],
    ids=["text", "visible", "web", "number", "flag", "text-uri"],
)
async def test_recording_keeps_native_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker: dict[str, object],
) -> None:
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    canary = "synthetic-password-canary"
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0].update(text=canary, **marker)
    driver.ui_tree["a11y_tree"].append(
        {"className": "TextView", "text": f"Copy: {canary}"}
    )

    async with fake_device(driver=driver) as phone:
        observation = await phone.observe(screenshot=False)
        async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
            await phone.tap(50, 60)

    (row,) = [
        json.loads(line)
        for line in (rec.run_dir / "steps.jsonl").read_text().splitlines()
    ]
    assert row["action"] == "tap"
    for phase in ("before", "after"):
        state = (rec.run_dir / f"screens/1.{phase}.json").read_text()
        assert canary in state
        assert row[phase] is not None
        assert "inputType" not in state and "a11y_tree" not in state
        assert (rec.run_dir / f"screens/1.{phase}.png").read_bytes() == (
            driver.screenshot_bytes
        )
    assert observation_fingerprint(observation) is not None
