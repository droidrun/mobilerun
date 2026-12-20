"""Schema-3 recording and replay against the real core device facade."""

from pathlib import Path
from typing import Annotated

import pytest
from mobilerun_core.domains import DictCredentials
from pydantic import BaseModel, Field, JsonValue

from mobilerun.core.extensions import Extension, compile_tools, tool
from mobilerun.core.operator import Operator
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
        operator = Operator(
            extensions=[await DictCredentials({"login": canary}).get("/login")]
        )
        operator.preflight(phone)
        async with ActionRecording(
            phone, runs_dir=tmp_path, extensions=operator.extensions
        ) as rec:
            (operation,) = operator.tools()
            await operation.invoke({"id": "/login", "field": "password"})
            rec.finish("succeeded")
    macro = build_macro(rec.run_dir / "steps.jsonl", "credential")
    assert canary not in macro.read_text()
    steps = load_macro(macro)
    async with fake_device(driver=driver) as phone:
        operator = Operator(
            extensions=[await DictCredentials({"login": canary}).get("/login")]
        )
        operator.preflight(phone)
        with pytest.raises(MacroMissingExtension):
            await MacroPlayer(phone).replay_macro(steps)
        assert driver.calls == []
        assert await MacroPlayer(phone, extensions=operator.extensions).replay_macro(
            steps
        )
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
        @tool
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
                (compiled,) = compile_tools([service])
                await compiled.invoke({"wireText": "ready"})
            else:
                await service.send("ready")
        steps = load_macro(build_macro(rec.run_dir / "steps.jsonl", "alias"))
        assert await MacroPlayer(phone, extensions=[service]).replay_macro(steps)
    assert [step.action.arguments for step in steps] == [
        {"name": "service.send", "arguments": {"wireText": "ready"}}
    ]
    assert seen == ["ready!", "ready!"]


@pytest.mark.anyio
async def test_resource_credential_records_and_replays_with_guard(
    tmp_path, monkeypatch
):
    from mobilerun_core.domains import FileCredentials

    from mobilerun.core.extensions import tool_dispatch_guard
    from mobilerun.core.operator import Operator

    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    path = tmp_path / "vault.yaml"
    path.write_text("app:\n  work:\n    password: replay-canary\n")
    path.chmod(0o600)
    item = await FileCredentials(path).get("app/work")
    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": "app"},
            "a11y_tree": [
                {
                    "className": "android.widget.EditText",
                    "isEditable": True,
                    "isFocused": True,
                    "boundsInScreen": {"left": 0, "top": 0, "right": 10, "bottom": 10},
                }
            ],
        }
    )
    operator = Operator(extensions=[item])
    seen = []
    args = {"id": "app/work", "field": "password"}
    async with fake_device(driver=driver) as phone:
        operator.preflight(phone)
        with tool_dispatch_guard(seen.append):
            async with ActionRecording(
                phone, runs_dir=tmp_path, extensions=operator.extensions
            ) as rec:
                (operation,) = operator.tools()
                await operation.invoke(args)
            macro = build_macro(rec.run_dir / "steps.jsonl", "resource")
            assert "replay-canary" not in macro.read_text()
            steps = load_macro(macro)
            assert [step.action.arguments for step in steps] == [
                {"name": "extensions.credential_type_field", "arguments": args}
            ]
            assert await MacroPlayer(
                phone, extensions=operator.extensions
            ).replay_macro(steps)
    assert [entry.canonical_name for entry in seen] == [
        "extensions.credential_type_field"
    ] * 2
    assert [a for name, a, _ in driver.calls if name == "input_text"] == [
        ("replay-canary",)
    ] * 2


@pytest.mark.anyio
async def test_mailbox_selection_records_and_replays_old_and_new_steps(
    tmp_path, monkeypatch
):
    from mobilerun_core.testing import FakeMailbox

    from mobilerun.core.extensions import Tool
    from mobilerun.core.operator import Operator

    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    old = MacroStep(
        schema_version=3,
        i=1,
        action="extension_call",
        args={"name": "extensions.mailbox_wait_for_otp", "arguments": {"id": "box"}},
    )
    box = FakeMailbox(id="box", codes=["123456"] * 3)
    selected = Operator(extensions=[box.wait_for_otp])
    (operation,) = selected.tools()
    assert operation.name == "mailbox_wait_for_otp"
    assert operation.canonical_name == "extensions.mailbox_wait_for_otp"
    assert [t.name for t in Operator(extensions=[box]).tools()] == [
        operation.name,
        "mailbox_messages",
    ]
    results = []
    invoke = Tool.invoke

    async def capture(self, arguments):
        result = await invoke(self, arguments)
        results.append((self.canonical_name, result))
        return result

    monkeypatch.setattr(Tool, "invoke", capture)
    async with fake_device() as phone:
        async with ActionRecording(
            phone, runs_dir=tmp_path, extensions=selected.extensions
        ) as rec:
            await operation.invoke({"id": "box"})
        (new,) = load_macro(build_macro(rec.run_dir / "steps.jsonl", "mailbox"))
        assert new.action.arguments == old.action.arguments
        player = MacroPlayer(phone, extensions=selected.extensions)
        assert await player.replay_macro([old])
        assert await player.replay_macro([new])
    assert results == [("extensions.mailbox_wait_for_otp", "123456")] * 3
