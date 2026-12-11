import json

import pytest
from mobilerun_core import Secret

from mobilerun.core.extensions import Extension, function
from mobilerun.core.runs import ActionRecording
from mobilerun.core.runs import recording as recording_module
from mobilerun.macro import build_macro
from mobilerun.macro.builder import load_macro
from tests.support.devices import fake_device


@pytest.mark.anyio
async def test_faulted_recorder_error_propagates_from_extension(tmp_path):
    class Example(Extension):
        @function
        async def submit(self) -> None:
            pass

    extension = Example(name="example")
    async with ActionRecording(
        fake_device(), runs_dir=tmp_path, extensions=[extension]
    ) as rec:
        rec._faulted = True
        with pytest.raises(RuntimeError, match="Recording sink failed"):
            await extension.submit()


@pytest.mark.anyio
async def test_secret_argument_is_not_recorded_or_replayed(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(
        recording_module.logger,
        "handlers",
        [*recording_module.logger.handlers, caplog.handler],
    )
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    canary = "secret-argument-canary-219"

    class Example(Extension):
        @function
        async def submit(self, value: Secret, label: str) -> None:
            assert value.reveal() == canary

    phone = fake_device()
    extension = Example(name="example")
    async with ActionRecording(phone, runs_dir=tmp_path, extensions=[extension]) as rec:
        await extension.submit(Secret(canary), "label-canary")
        await phone.tap(1, 2)

    path = rec.run_dir / "steps.jsonl"
    text = path.read_text()
    row, tap = map(json.loads, text.splitlines())
    assert canary not in text
    assert row["unserializable_args"] == ["value"]
    assert row["args"]["arguments"] is None
    assert "value" in caplog.text and "extension_call" in caplog.text
    assert canary not in caplog.text and "label-canary" not in caplog.text
    macro = build_macro(path, "secret-argument")
    assert [step.i for step in load_macro(macro)] == [tap["i"]]
    assert canary not in macro.read_text()
