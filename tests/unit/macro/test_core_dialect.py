"""Schema-2 recording and replay against the real core device facade."""

from pathlib import Path

import pytest
from mobilerun_core import Secret
from pydantic import BaseModel, JsonValue

from mobilerun.core.credentials import DictCredentials
from mobilerun.core.runs import ActionRecording
from mobilerun.macro import (
    MacroError,
    MacroOperator,
    MacroPlayer,
    MacroSecretError,
    MacroStep,
    build_macro,
    load_macro,
)
from mobilerun.models.results import ExecutionResult
from tests.support.devices import FakeDriver, fake_device
from tests.support.macro import read_run_steps


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("verb", "args"),
    [
        ("tap", {"x": 10, "y": 20}),
        ("swipe", {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "ms": 300}),
        ("drag", {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "ms": 1200}),
        ("type", {"text": "hello", "clear": True, "humanize": False, "wpm": 23}),
        ("key", {"name_or_code": "home"}),
        ("start_app", {"app_id": "example.app", "activity": ".Demo"}),
        ("stop_app", {"app_id": "example.app"}),
        ("wait", {"seconds": 0}),
    ],
)
async def test_round_trip(
    verb: str,
    args: dict[str, JsonValue],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    original, replayed = FakeDriver(), FakeDriver()
    async with fake_device(driver=original) as phone:
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            await getattr(phone, verb)(**args)
            rec.finish("succeeded")
    macro = build_macro(rec.run_dir / "steps.jsonl", "roundtrip")
    (step,) = load_macro(macro)
    assert step.schema_version == 2 and step.action.name == verb
    assert args.items() <= step.action.arguments.items()
    async with fake_device(driver=replayed) as phone:
        async with ActionRecording(phone, runs_dir=tmp_path) as replay:
            result: ExecutionResult[BaseModel] = await MacroOperator(macro).do(
                phone, "ignored"
            )
            replay.finish("succeeded")
    assert result.success and result.steps == 1
    assert replayed.calls == original.calls
    (replayed_step,) = read_run_steps(replay.run_dir)
    assert (
        replayed_step.action.name == verb
        and replayed_step.action.arguments == step.action.arguments
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "args"),
    [("aclose", {}), ("tap", {"x": "12", "y": 20}), ("type_secret", {"secret": "***"})],
)
async def test_all_rows_preflight_even_outside_selected_slice(
    action: str, args: dict[str, JsonValue]
) -> None:
    driver = FakeDriver()
    first = MacroStep(schema_version=2, i=1, action="tap", args={"x": 10, "y": 20})
    invalid = MacroStep(schema_version=2, i=2, action=action, args=args)
    async with fake_device(driver=driver) as phone:
        with pytest.raises(MacroError):
            await MacroPlayer(phone).replay_macro([first, invalid], max_steps=1)
    assert driver.calls == []


@pytest.mark.anyio
async def test_recorded_secret_reference_resolves_without_persisting_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    canary = "synthetic-password-canary"
    driver = FakeDriver()
    async with fake_device() as phone:
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            async with rec.extension_call("vault.type_secret", {"name": "login"}):
                await phone.type_secret(Secret(canary))
            rec.finish("succeeded")
    macro = build_macro(rec.run_dir / "steps.jsonl", "credential")
    assert canary not in macro.read_text()
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": canary}, device=phone)
        result: ExecutionResult[BaseModel] = await MacroOperator(
            macro, extensions=[vault]
        ).do(phone, "ignored")
    assert result.success
    assert any(
        name == "input_text" and args == (canary,) for name, args, _ in driver.calls
    )
    assert canary not in caplog.text


@pytest.mark.anyio
async def test_bare_secret_keeps_mask_but_cannot_guess_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    canary = "synthetic-bare-secret"
    async with fake_device() as phone:
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            await phone.type_secret(Secret(canary), clear=True)
            rec.finish("succeeded")
    path = build_macro(rec.run_dir / "steps.jsonl", "masked")
    (step,) = load_macro(path)
    assert step.action.arguments == {"secret": "***", "clear": True}
    assert canary not in path.read_text()
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": canary}, device=phone)
        with pytest.raises(MacroSecretError, match="No credential reference"):
            await MacroOperator(path, extensions=[vault]).do(phone, "ignored")
    assert driver.calls == []
