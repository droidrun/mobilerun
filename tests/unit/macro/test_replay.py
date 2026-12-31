"""Guarded playback preserves the phase and original row position."""

from typing import Any

import pytest

from mobilerun.macro import (
    MacroMismatch,
    MacroOperator,
    MacroPlayer,
    MacroStep,
    load_macro,
)
from mobilerun.macro.builder import _replay_snapshot
from mobilerun.models import Fingerprint
from tests.support.devices import FakeDriver, fake_device
from tests.support.macro import write_macro

READY = Fingerprint(app="example.app", activity=None, elements=("class:EditText",))
DONE = Fingerprint(app="example.done", activity=None, elements=())


def _step(**fields):
    return MacroStep(
        **{
            "schema_version": 3,
            "i": 7,
            "action": "tap",
            "args": {"x": 60, "y": 40},
            **fields,
        }
    )


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("phase", ["before", "action", "after"])
async def test_divergence_reports_original_index_and_phase(phase):
    driver = FakeDriver(
        failures={"tap": OSError("not accepted")} if phase == "action" else {}
    )
    if phase == "before":
        driver.ui_tree["phone_state"]["packageName"] = "wrong.app"
    step = _step(before=READY, after=DONE)
    async with fake_device(driver=driver) as device:
        player = MacroPlayer(device, state_timeout=0)
        with pytest.raises(MacroMismatch, match=rf"step 7.*{phase}") as caught:
            await player.replay_macro([_step(i=2), step], start_from_step=1)
    assert caught.value.step is step
    assert caught.value.phase == phase
    expected_calls = [] if phase == "before" else [("tap", (60, 40), {})]
    assert [call for call in driver.calls if call[0] == "tap"] == expected_calls


@pytest.mark.anyio
@pytest.mark.parametrize("guard", ["before", "after"])
async def test_missing_observed_evidence_cannot_pass_present_guard(guard):
    driver = FakeDriver(failures={"get_ui_tree": OSError("not available")})
    async with fake_device(driver=driver) as device:
        player = MacroPlayer(device, state_timeout=0, state_threshold=0)
        with pytest.raises(MacroMismatch) as caught:
            await player.play_step(_step(**{guard: READY}))
    assert caught.value.phase == guard
    assert caught.value.observed is None


@pytest.mark.anyio
async def test_guard_reads_fresh_trees_without_formatting_prompts(monkeypatch):
    def reject_prompt(*args, **kwargs):
        pytest.fail("Macro guards should not render model prompts")

    monkeypatch.setattr("mobilerun.core.screen.provider.format_screen", reject_prompt)
    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        player = MacroPlayer(device)
        assert await player.get_current_fingerprint() == READY
        driver.ui_tree = {
            "phone_state": {"packageName": "example.done"},
            "a11y_tree": [],
        }
        assert await player.get_current_fingerprint() == DONE
    assert [call[0] for call in driver.calls] == ["get_ui_tree", "get_ui_tree"]


@pytest.mark.anyio
async def test_guard_polls_and_uses_saved_coordinates():
    class LoadingDriver(FakeDriver):
        async def get_ui_tree(self, *, filter: bool = True) -> dict[str, Any]:
            tree = await super().get_ui_tree(filter=filter)
            if len(self.calls) == 1:
                tree["phone_state"]["packageName"] = "loading.app"
            return tree

    driver = LoadingDriver()
    async with fake_device(driver=driver) as device:
        await MacroPlayer(device, state_timeout=0.5, state_poll_interval=0).play_step(
            _step(before=READY)
        )
    assert [call[0] for call in driver.calls] == ["get_ui_tree", "get_ui_tree", "tap"]
    assert driver.calls[-1] == ("tap", (60, 40), {})


@pytest.mark.anyio
async def test_false_type_stops_at_action_without_checking_after():
    class RejectText(FakeDriver):
        async def input_text(
            self,
            text: str,
            *,
            clear: bool = False,
            humanize: bool = False,
            wpm: int = 0,
        ) -> bool:
            await super().input_text(text, clear=clear, humanize=humanize, wpm=wpm)
            return False

    driver = RejectText()
    async with fake_device(driver=driver) as device:
        with pytest.raises(MacroMismatch) as caught:
            await MacroPlayer(device).play_step(
                _step(
                    action="type", args={"text": "offline", "clear": True}, after=DONE
                )
            )
    assert caught.value.phase == "action"
    assert [call[0] for call in driver.calls] == ["input_text"]


@pytest.mark.anyio
async def test_operator_consumes_preflight_snapshot_even_if_file_changes(tmp_path):
    path = write_macro(tmp_path)
    snapshot = load_macro(path)
    token = _replay_snapshot.set((path, snapshot))
    try:
        write_macro(
            tmp_path, rows=[{"i": 2, "action": "tap", "args": {"x": 1, "y": 2}}]
        )
        driver = FakeDriver(device_id="macro-phone")
        async with fake_device(driver=driver) as device:
            result = await MacroOperator().do(device, str(path))
    finally:
        _replay_snapshot.reset(token)
    assert result.success and result.steps == 1
    assert result.device == type(device).__name__
    assert driver.calls == [("tap", (10, 20), {})]
