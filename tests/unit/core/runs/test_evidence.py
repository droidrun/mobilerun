import json
from pathlib import Path

import pytest

from mobilerun.core.runs import ScreenRecording, observation_fingerprint
from mobilerun.core.runs.evidence import ScreenSample
from mobilerun.core.screen import ScreenProvider
from mobilerun.utils.redaction import Redactor, secret_scope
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

    files = sample.save(tmp_path, 1, "before", Redactor())
    assert set(files) == ({"png"} if failed_read == "get_ui_tree" else {"json"})


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("app", "local_mask", "scoped_mask", "prompt_app", "replay_app"),
    [
        ("example.app", (), (), "example.app", "example.app"),
        (None, (), (), None, None),
        ("example.private", ("private",), (), None, None),
        ("example.private", (), ("private",), "example.private", None),
        ("example.***", (), (), None, "example.***"),
    ],
    ids=["safe", "empty", "run-mask", "scope-mask", "literal-marker"],
)
async def test_prompt_and_replay_keep_distinct_fingerprint_masking(
    app: str | None,
    local_mask: tuple[str, ...],
    scoped_mask: tuple[str, ...],
    prompt_app: str | None,
    replay_app: str | None,
) -> None:
    driver = FakeDriver(ui_tree={"phone_state": {"packageName": app}, "a11y_tree": []})
    redactor = Redactor()
    redactor.remember_sensitive(local_mask)
    with secret_scope(*scoped_mask):
        async with fake_device(driver=driver) as device:
            prompt = (
                await ScreenProvider(device, redactor=redactor).observe()
            ).fingerprint
            observation = await device.observe(screenshot=False)
            assert observation.tree_present
            replay = observation_fingerprint(observation, redactor=redactor)
    assert (prompt.app if prompt else None) == prompt_app
    assert (replay.app if replay else None) == replay_app
    assert (prompt is None) == (prompt_app is None)
    assert (replay is None) == (replay_app is None)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("marker", "secure"),
    [
        ({"inputType": 129}, True),
        ({"inputType": 0x91}, True),
        ({"inputType": "0xe1"}, True),
        ({"inputType": 0x1012}, True),
        ({"isPassword": True}, True),
        ({"inputType": 0x11}, False),  # Text URI, not a number password.
    ],
    ids=["text", "visible", "web", "number", "flag", "text-uri"],
)
async def test_recording_masks_native_password_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker: dict[str, object],
    secure: bool,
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
        if (canary not in state) is not secure:
            pytest.fail(f"Wrong {phase} JSON masking")
        assert (row[phase] is None) is secure
        ui = json.loads(state)["ui"]
        if secure:
            assert ui["focused_text"] == "***"
            assert [node["text"] for node in ui["elements"]] == ["***", "***"]
        assert "inputType" not in state and "a11y_tree" not in state
        assert (rec.run_dir / f"screens/1.{phase}.png").read_bytes() == (
            driver.screenshot_bytes
        )
    assert (observation_fingerprint(observation) is None) is secure
