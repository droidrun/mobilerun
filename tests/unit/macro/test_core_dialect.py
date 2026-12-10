"""Schema-3 recording and replay against the real core device facade."""

from pathlib import Path
from typing import Annotated

import pytest
from pydantic import BaseModel, Field, JsonValue

from mobilerun.core.credentials import DictCredentials
from mobilerun.core.extensions import Extension, compile_tools, function
from mobilerun.core.runs import ActionRecording
from mobilerun.macro import (
    MacroError,
    MacroOperator,
    MacroPlayer,
    MacroStep,
    build_macro,
    load_macro,
)
from mobilerun.macro.errors import MacroMissingExtension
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
    assert step.schema_version == 3 and step.action.name == verb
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
    first = MacroStep(schema_version=3, i=1, action="tap", args={"x": 10, "y": 20})
    invalid = MacroStep(schema_version=3, i=2, action=action, args=args)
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
        vault = DictCredentials({"login": canary}, device=phone)
        async with ActionRecording(phone, runs_dir=tmp_path, extensions=[vault]) as rec:
            await vault.type_secret("login")
            rec.finish("succeeded")
    macro = build_macro(rec.run_dir / "steps.jsonl", "credential")
    assert canary not in macro.read_text()
    steps = load_macro(macro)
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"login": canary}, device=phone)
        with pytest.raises(MacroMissingExtension):
            await MacroPlayer(phone).replay_macro(steps)
        assert driver.calls == []
        assert await MacroPlayer(phone, extensions=[vault]).replay_macro(steps)
    assert any(
        name == "input_text" and args == (canary,) for name, args, _ in driver.calls
    )
    assert canary not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("via_tool", [False, True])
async def test_recorded_aliased_extension_argument_replays(
    tmp_path, monkeypatch, via_tool
):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    seen = []

    class Service(Extension):
        @function
        async def send(
            self,
            text: Annotated[
                str, Field(validation_alias="wireText", serialization_alias="outText")
            ],
            suffix: str = "!",
        ) -> None:
            seen.append(text + suffix)

    service = Service(name="service")
    async with fake_device() as phone:
        async with ActionRecording(
            phone, runs_dir=tmp_path, extensions=[service]
        ) as rec:
            if via_tool:
                (tool,) = compile_tools([service])
                await tool.invoke({"wireText": "ready"})
            else:
                await service.send("ready")
        steps = load_macro(build_macro(rec.run_dir / "steps.jsonl", "alias"))
        assert await MacroPlayer(phone, extensions=[service]).replay_macro(steps)
    assert [step.action.arguments for step in steps] == [
        {"name": "service.send", "arguments": {"wireText": "ready"}}
    ]
    assert seen == ["ready!", "ready!"]
