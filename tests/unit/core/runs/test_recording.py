import asyncio
import json
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mobilerun_core import (
    Action,
    ActionEvent,
    ActionHookError,
    ActionHooksAlreadyInstalledError,
    Device,
    Secret,
    Socks5Proxy,
    UnsupportedOperation,
)
from mobilerun_core.domains import DictCredentials
from mobilerun_core.testing import FakeMailbox
from mobilerun_sdk import AsyncPhoneNumber
from pydantic import BaseModel

from mobilerun.clients.cloud.resources import numbers
from mobilerun.core.extensions import Extension, ToolCall, compile_tools, run_tool, tool
from mobilerun.core.operator import Operator
from mobilerun.core.operator.bindings import bind_actions
from mobilerun.core.phone_number import messages, wait_for_code
from mobilerun.core.runs import (
    ActionRecording,
    ScreenRecording,
    recording_scope,
    screen,
)
from mobilerun.core.runs import recording as recording_module
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.macro import build_macro
from mobilerun.macro.builder import load_macro
from mobilerun.macro.errors import MacroError
from mobilerun.macro.models import MacroStep
from mobilerun.macro.player import MacroPlayer
from mobilerun.models import RunStep, SmsMessage
from tests.support.devices import FakeDriver, fake_device


@pytest.fixture(autouse=True)
def no_screen_settle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")


def rows(directory: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (directory / "steps.jsonl").read_text().splitlines()
    ]


def manifest(directory: Path) -> dict:
    return json.loads((directory / "run.json").read_text())


def assert_absent_from_run(directory: Path, canary: str) -> None:
    for path in directory.rglob("*"):
        if path.is_file() and canary.encode() in path.read_bytes():
            pytest.fail(f"Sensitive input was written to {path.name}", pytrace=False)


@pytest.mark.anyio
async def test_unserializable_action_argument_is_marked_and_omitted(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setattr(recording_module.logger, "propagate", True)
    from mobilerun.macro import builder

    monkeypatch.setattr(builder.logger, "propagate", True)
    monkeypatch.setattr(
        recording_module.logger,
        "handlers",
        [*recording_module.logger.handlers, caplog.handler],
    )
    monkeypatch.setattr(
        builder.logger, "handlers", [*builder.logger.handlers, caplog.handler]
    )

    class Unserializable:
        def __repr__(self):
            return "private-value-canary"

    phone = fake_device()
    now = datetime.now(UTC)
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        await rec.after_action(
            phone,
            ActionEvent(
                Action("tap", {"x": Unserializable(), "y": 2}, "device"),
                now,
                now,
                True,
                None,
            ),
        )
        await phone.tap(3, 4)
    bad, good = rows(rec.run_dir)
    assert bad["unserializable_args"] == ["x"]
    assert good["args"] == {"x": 3, "y": 4}
    assert "tap" in caplog.text and "x" in caplog.text
    assert "private-value-canary" not in caplog.text
    caplog.clear()
    macro = build_macro(rec.run_dir / "steps.jsonl", "safe")
    assert [step.i for step in load_macro(macro)] == [2]
    assert "1" in caplog.text and "omitt" in caplog.text.lower()


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["unregistered", "direct", "replay", "veto"])
async def test_vault_typing_records_only_outer_tool_reference(tmp_path, mode):
    canary = "vault-recording-canary"
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    operator = Operator(
        extensions=[await DictCredentials({"login": canary}).get("/login")]
    )
    operator.preflight(phone)
    (operation,) = operator.tools()
    reference = {
        "name": "extensions.credential_type_field",
        "arguments": {"id": "/login", "field": "password"},
    }
    extensions = [] if mode == "unregistered" else operator.extensions
    async with ActionRecording(phone, runs_dir=tmp_path, extensions=extensions) as rec:
        if mode == "replay":
            await MacroPlayer(phone, extensions=operator.extensions).play_step(
                MacroStep(
                    schema_version=3, i=1, action="extension_call", args=reference
                )
            )
        else:
            with recording_scope(enabled=mode != "veto"):
                await operation.invoke(reference["arguments"])
        await phone.tap(1, 2)
    await operation.invoke(reference["arguments"])
    assert operator.extensions[0].recorder is None
    assert [args for name, args, _ in driver.calls if name == "input_text"] == [
        (canary,),
        (canary,),
    ]
    assert_absent_from_run(rec.run_dir, canary)
    written = rows(rec.run_dir)
    expected = {
        "unregistered": ["type_secret", "tap"],
        "direct": ["extension_call", "tap"],
        "replay": ["extension_call", "tap"],
        "veto": ["tap"],
    }
    assert [row["action"] for row in written] == expected[mode]
    if mode in {"direct", "replay"}:
        assert written[0]["args"] == reference


@pytest.mark.anyio
async def test_shared_extension_is_recorded_in_each_tasks_recording(tmp_path):
    class Example(Extension):
        @tool
        async def submit(self, worker: str) -> None:
            pass

    extension = Example()
    first_ready, second_ready = asyncio.Event(), asyncio.Event()

    async def worker(label, ready, other_ready):
        async with ActionRecording(
            fake_device(), runs_dir=tmp_path, extensions=[extension]
        ) as rec:
            ready.set()
            await other_ready.wait()
            assert extension.recorder is rec
            await extension.submit(label)
        assert extension.recorder is None
        (row,) = rows(rec.run_dir)
        return row["args"]["arguments"]

    assert await asyncio.gather(
        worker("first", first_ready, second_ready),
        worker("second", second_ready, first_ready),
    ) == [{"worker": "first"}, {"worker": "second"}]


@pytest.mark.anyio
async def test_action_recording_can_exit_in_another_task(tmp_path):
    phone = fake_device()
    rec = ActionRecording(phone, runs_dir=tmp_path)
    await rec.__aenter__()
    await phone.tap(1, 2)
    await asyncio.create_task(rec.__aexit__(None, None, None))
    assert manifest(rec.run_dir)["status"] == "cancelled"
    async with ActionRecording(phone, runs_dir=tmp_path):
        await phone.tap(3, 4)


@pytest.mark.anyio
@pytest.mark.parametrize("filtered", [False, True])
async def test_recording_extension_filter_uses_instance_identity(tmp_path, filtered):
    class Example(Extension):
        @tool
        async def submit(self, label: str) -> None:
            pass

    included, extra = Example(), Example()
    options = {"extensions": [included]} if filtered else {}
    async with ActionRecording(fake_device(), runs_dir=tmp_path, **options) as rec:
        assert included.recorder is rec
        assert extra.recorder is (None if filtered else rec)
        await included.submit("included")
        await extra.submit("extra")
    written = rows(rec.run_dir)
    assert all(row["action"] == "extension_call" for row in written)
    assert [row["args"]["arguments"]["label"] for row in written] == (
        ["included"] if filtered else ["included", "extra"]
    )


@pytest.mark.anyio
@pytest.mark.parametrize("raises", [False, True])
async def test_decorated_extension_records_failed_outcome(tmp_path, raises):
    phone = fake_device()

    class Example(Extension):
        @tool
        async def run(self) -> bool:
            if raises:
                raise ValueError("private error details")
            return False

    extension = Example()
    rec = ActionRecording(phone, runs_dir=tmp_path, extensions=[extension])
    if raises:
        with pytest.raises(ToolInvocationError, match="Tool 'extension.run' failed"):
            async with rec:
                await extension.run()
    else:
        async with rec:
            assert await extension.run() is False
    assert extension.recorder is None
    (row,) = rows(rec.run_dir)
    assert row["ok"] is False
    assert row["error"] == ("ValueError" if raises else "returned_false")
    assert row["result"] is (None if raises else False)
    assert_absent_from_run(rec.run_dir, "private error details")


@pytest.fixture
def mailbox_with_code() -> FakeMailbox:
    return FakeMailbox(codes=["761823"])


@pytest.mark.anyio
@pytest.mark.parametrize("channel", ["email", "sms"])
async def test_verification_code_is_recorded_and_replayed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mailbox_with_code: FakeMailbox,
    channel: str,
) -> None:
    canary = "761823"
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    message = numbers.MessageItem.model_validate(
        {
            "id": "sms",
            "kind": "message",
            "direction": "inbound",
            "body": f"Your code is {canary}",
            "status": "received",
            "createdAt": datetime.now(UTC),
            "occurredAt": datetime.now(UTC),
        }
    )
    resource = (
        mailbox_with_code if channel == "email" else _number_with_message(message)
    )

    phone = fake_device()
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        await phone.tap(1, 2)
        await phone.type(
            (await resource.wait_for_otp()).code
            if channel == "email"
            else await wait_for_code(resource)
        )
    _, typed = rows(rec.run_dir)
    assert typed["ok"] and typed["args"]["text"] == canary
    macro = build_macro(rec.run_dir / "steps.jsonl", "tap-only")
    assert [(step.i, step.action.name) for step in load_macro(macro)] == [
        (1, "tap"),
        (2, "type"),
    ]


@pytest.mark.anyio
async def test_recording_keeps_code_in_mapped_message(tmp_path, monkeypatch):
    canary = "761823"
    item = numbers.MessageItem.model_construct(
        id="sms",
        direction="inbound",
        body=f"Your code is {canary}",
        status="received",
        occurredAt=datetime.now(UTC),
    )
    number = _number_with_message(item)
    phone = fake_device()
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        (message,) = await messages(number)
        assert isinstance(message, SmsMessage)
        await phone.type(canary)
    assert rows(rec.run_dir)[0]["args"]["text"] == canary


@pytest.mark.anyio
async def test_code_read_does_not_change_other_recordings(
    tmp_path: Path, mailbox_with_code: FakeMailbox
) -> None:
    first, second, other = (fake_device() for _ in range(3))
    other_started = asyncio.Event()
    read_ready = asyncio.Event()

    async def independent() -> ActionRecording:
        async with ActionRecording(other, runs_dir=tmp_path) as rec:
            other_started.set()
            await read_ready.wait()
            # This task never reads an OTP; its text is not a known secret here.
            await other.type("761823")
        return rec

    other_task = asyncio.create_task(independent())
    try:
        await asyncio.wait_for(other_started.wait(), timeout=2)
        async with ActionRecording(first, runs_dir=tmp_path) as outer:
            async with ActionRecording(second, runs_dir=tmp_path) as inner:
                code = (await mailbox_with_code.wait_for_otp()).code
                read_ready.set()
                await second.type(f"code: {code}")
            await first.type(code)
            await first.type("outer-mask")
        unrelated = await other_task
    finally:
        if not other_task.done():
            other_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await other_task

    assert rows(outer.run_dir)[0]["args"]["text"] == "761823"
    assert rows(inner.run_dir)[0]["args"]["text"] == "code: 761823"
    if rows(unrelated.run_dir)[0]["args"]["text"] != "761823":
        pytest.fail("An unrelated recording changed ordinary text", pytrace=False)


@pytest.mark.anyio
async def test_core_clipboard_payload_and_screen_evidence(
    tmp_path: Path,
) -> None:
    canary = "clipboard-canary"
    driver = FakeDriver()
    driver.supported.add("set_clipboard")
    phone = fake_device(driver=driver)
    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await phone.set_clipboard(canary)
    assert_absent_from_run(rec.run_dir, canary)
    (row,) = rows(rec.run_dir)
    assert row["ok"] and row["args"] == {"value": "***"}
    assert row["after"] is not None
    state = json.loads((rec.run_dir / row["screens"]["after"]["json"]).read_text())
    assert isinstance(state["ui"], dict)


@pytest.mark.anyio
async def test_proxy_credentials_are_masked_in_recorded_failure(tmp_path: Path) -> None:
    canary = "proxy-password-canary"
    proxy = Socks5Proxy("proxy.example.test", 1080, password=Secret(canary))
    async with fake_device() as phone:
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            with pytest.raises(UnsupportedOperation):
                await phone.set_proxy(proxy)

    assert_absent_from_run(rec.run_dir, canary)
    (row,) = rows(rec.run_dir)
    assert row["action"] == "set_proxy" and row["ok"] is False
    assert row["args"]["proxy"] == "***"


@pytest.mark.anyio
async def test_action_rows_use_core_arguments_and_record_outcomes(
    tmp_path: Path,
) -> None:
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        assert rec.device is phone
        with rec.collect_steps() as committed:
            await phone.tap(10, 20)
            assert await phone.type("hello") is True
            with pytest.raises(ValueError) as failure:
                await phone.key("power")
            with recording_scope(by="agent"):
                await phone.wait(0)
        assert committed == [1, 2, 3, 4]
        rec.finish("succeeded")

    written = rows(rec.run_dir)
    assert [row["action"] for row in written] == ["tap", "type", "key", "wait"]
    assert [row["i"] for row in written] == [1, 2, 3, 4]
    assert all(row["schema_version"] == 3 and row["screens"] is None for row in written)
    assert written[0]["args"] == {"x": 10, "y": 20}
    assert written[1]["args"] == {
        "text": "hello",
        "clear": False,
        "humanize": None,
        "wpm": None,
    }
    assert written[1]["result"] is True and written[1]["error"] is None
    assert written[2]["ok"] is False and written[2]["result"] is None
    assert written[2]["error"] == type(failure.value).__name__
    assert written[3]["args"] == {"seconds": 0} and written[3]["by"] == "agent"
    assert [call[0] for call in driver.calls] == ["tap", "input_text"]
    times = [
        datetime.fromisoformat(row[key])
        for row in written
        for key in ("started_at", "finished_at")
    ]
    assert times == sorted(times)
    assert manifest(rec.run_dir)["schema_version"] == 3
    assert manifest(rec.run_dir)["status"] == "succeeded"


@pytest.mark.anyio
async def test_successful_element_taps_are_replayable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "password-element-canary"
    async with fake_device(driver=driver) as phone:
        observation = await phone.observe()
        assert observation.elements is not None
        (element,) = observation.elements
        assert element.text == "password-element-canary"
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            await phone.tap_element(element)

    (row,) = rows(rec.run_dir)
    steps_path = rec.run_dir / "steps.jsonl"
    taps = [call for call in driver.calls if call[0] == "tap"]
    assert row["schema_version"] == 3
    assert row["result"] is None
    assert taps == [("tap", (20, 30), {})]
    assert row["action"] == "tap"
    assert row["args"] == {"x": 20, "y": 30}
    assert row["ok"] is True and row["error"] is None
    macro = build_macro(steps_path, "element-tap")
    replay_driver = FakeDriver()
    async with fake_device(driver=replay_driver) as replay_phone:
        assert await MacroPlayer(replay_phone).replay_macro(load_macro(macro))
    assert replay_driver.calls == [("tap", (20, 30), {})]


@pytest.mark.anyio
async def test_failed_element_tap_leaves_no_element_text_in_steps(
    tmp_path: Path,
) -> None:
    canary = "password-element-canary"
    driver = FakeDriver(failures={"tap": ValueError("tap failed")})
    driver.ui_tree["a11y_tree"][0]["text"] = canary
    async with fake_device(driver=driver) as phone:
        observation = await phone.observe()
        (element,) = observation.elements
        assert element.text == canary
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            with pytest.raises(ValueError, match="tap failed"):
                await phone.tap_element(element)

    (row,) = rows(rec.run_dir)
    assert row["action"] == "tap_element" and row["ok"] is False
    assert "element" not in row["args"]
    steps_path = rec.run_dir / "steps.jsonl"
    assert canary not in steps_path.read_text()
    with pytest.raises(MacroError, match="No replayable steps"):
        build_macro(steps_path, "failed-element-tap")


@pytest.mark.anyio
async def test_exit_releases_hooks_without_closing_device(tmp_path: Path) -> None:
    phone = fake_device()
    with pytest.raises(LookupError, match="body error"):
        async with ActionRecording(phone, runs_dir=tmp_path) as first:
            await phone.tap(1, 1)
            with pytest.raises(ActionHooksAlreadyInstalledError):
                async with ActionRecording(phone, runs_dir=tmp_path):
                    pytest.fail("second recorder attached")
            raise LookupError("body error")
    async with ActionRecording(phone, runs_dir=tmp_path) as second:
        await phone.tap(2, 2)
    await phone.tap(3, 3)
    assert [row["args"]["x"] for row in rows(first.run_dir)] == [1]
    assert [row["args"]["x"] for row in rows(second.run_dir)] == [2]
    assert manifest(first.run_dir)["status"] == "failed"
    assert manifest(second.run_dir)["status"] == "cancelled"


@pytest.mark.anyio
async def test_custom_after_hook_and_explicit_failed_finish(tmp_path: Path) -> None:
    class CustomRecording(ActionRecording):
        async def after_action(self, device: Device, event: ActionEvent) -> None:
            if event.action.name == "wait":
                raise LookupError("sink failed after dispatch")
            await super().after_action(device, event)

    phone = fake_device()
    async with CustomRecording(phone, runs_dir=tmp_path) as rec:
        await phone.tap(1, 2)
        with pytest.raises(ActionHookError):
            await phone.wait(0)
        rec.finish("failed")
    assert [row["action"] for row in rows(rec.run_dir)] == ["tap"]
    assert manifest(rec.run_dir)["status"] == "failed"
    await phone.wait(0)


@pytest.mark.anyio
@pytest.mark.parametrize("suppression", ["veto", "extension"])
async def test_suppressed_action_does_not_convert_arguments(
    tmp_path, monkeypatch, suppression
):
    convert = Mock(wraps=recording_module.to_jsonable_python)
    monkeypatch.setattr(recording_module, "to_jsonable_python", convert)
    phone = fake_device()
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        if suppression == "veto":
            with recording_scope(enabled=False):
                await phone.type("secret")
                convert.assert_not_called()
        else:
            async with rec.record_extension("example", {}):
                convert.reset_mock()
                await phone.type("secret")
                convert.assert_not_called()


@pytest.mark.anyio
async def test_extension_call_suppresses_nested_rows_and_keeps_args(
    tmp_path: Path,
) -> None:
    phone = fake_device()

    class Mail(Extension):
        @tool
        async def confirm(self, text: str) -> str:
            await asyncio.create_task(phone.tap(1, 2))
            await self.helper()
            return "do not persist this service response"

        @tool
        async def helper(self) -> None:
            await phone.wait(0)

    mail = Mail(name="mail")
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        await mail.confirm("code: 482 913")
        await phone.tap(3, 4)
    written = rows(rec.run_dir)
    assert [row["action"] for row in written] == ["extension_call", "tap"]
    assert written[0]["args"] == {
        "name": "mail.confirm",
        "arguments": {"text": "code: 482 913"},
    }
    assert written[0]["result"] is None


@pytest.mark.anyio
async def test_bound_native_tool_uses_only_the_device_recording(tmp_path):
    phone = fake_device()
    (tap,) = bind_actions(phone, ["tap"], wait_duration=0)
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        await tap.invoke({"x": 1, "y": 2}, None)
    (row,) = rows(rec.run_dir)
    assert row["action"] == "tap" and row["args"] == {"x": 1, "y": 2}


@pytest.mark.anyio
async def test_local_tool_records_screens_and_keeps_replayable_steps(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    phone = fake_device()
    call = ToolCall("local_tap", "local_tap", {"x": 1, "y": 2}, "local")

    class Example(Extension):
        @tool
        async def submit(self) -> None:
            pass

    extension = Example()

    async def outer():
        await phone.tap(1, 2)
        await extension.submit()

    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await run_tool(call, outer)

    raw_tap, raw_extension, raw_tool = rows(rec.run_dir)
    row = RunStep.model_validate(raw_tool)
    assert row.action.name == "tool_call" and row.action.scope == "tool"
    assert row.action.arguments == {"name": "local_tap", "arguments": {"x": 1, "y": 2}}
    assert row.screens is not None
    for phase in ("before", "after"):
        assert (rec.run_dir / row.screens[phase]["json"]).is_file()
    assert raw_tap["args"] == {"x": 1, "y": 2}
    assert raw_extension["action"] == "extension_call"
    macro = build_macro(rec.run_dir / "steps.jsonl", "with-local-tool")
    assert [step.i for step in load_macro(macro)] == [raw_tap["i"], raw_extension["i"]]


@pytest.mark.anyio
async def test_local_method_records_arguments_without_receiver(tmp_path):
    class Example:
        @tool
        async def submit(instance, count: int) -> None:
            pass

    async with ActionRecording(fake_device(), runs_dir=tmp_path) as rec:
        await Example().submit(2)
    (row,) = rows(rec.run_dir)
    assert row["args"] == {"name": "submit", "arguments": {"count": 2}}


@pytest.mark.anyio
async def test_tool_records_no_nested_input(tmp_path):
    phone = fake_device()

    class Form(Extension):
        @tool()
        async def fill(self, text: str) -> None:
            await phone.type(text)
            await phone.tap(1, 2)

    form = Form(name="form")
    (compiled,) = compile_tools([form])
    canary = "sensitive-tool-input"
    async with ActionRecording(phone, runs_dir=tmp_path, extensions=[form]) as rec:
        await compiled.invoke({"text": canary})
    (row,) = rows(rec.run_dir)
    assert row["action"] == "extension_call"
    assert row["args"]["arguments"] == {"text": canary}


@pytest.mark.anyio
async def test_extension_call_snapshots_typed_arguments_before_execution(tmp_path):
    class Mode(Enum):
        FAST = "fast"

    class Options(BaseModel):
        names: list[str]

    options = Options(names=["before"])
    async with ActionRecording(fake_device(), runs_dir=tmp_path) as rec:
        async with rec.record_extension(
            "example.run", {"mode": Mode.FAST, "options": options}
        ):
            options.names.append("after")
    (row,) = rows(rec.run_dir)
    assert row["args"]["arguments"] == {
        "mode": "fast",
        "options": {"names": ["before"]},
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "circular", [False, True], ids=["non-utf8-bytes", "circular-list"]
)
async def test_unserializable_extension_args_do_not_block_call_or_enter_macro(
    tmp_path, monkeypatch, circular, caplog
):
    from mobilerun.macro import builder

    monkeypatch.setattr(
        builder.logger, "handlers", [*builder.logger.handlers, caplog.handler]
    )
    monkeypatch.setattr(
        recording_module.logger,
        "handlers",
        [*recording_module.logger.handlers, caplog.handler],
    )
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    if circular:
        value = []
        value.append(value)
    else:
        value = b"\xff"

    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        async with rec.record_extension(
            "example.run", {"value": value, "label": "keep"}
        ):
            await phone.tap(1, 2)
        await phone.tap(3, 4)

    assert driver.calls == [("tap", (1, 2), {}), ("tap", (3, 4), {})]
    row, tap = rows(rec.run_dir)
    assert row["action"] == "extension_call" and row["ok"]
    assert row["args"]["arguments"] is None
    assert row["unserializable_args"] == ["value"]
    assert "extension_call" in caplog.text and "value" in caplog.text
    assert "keep" not in caplog.text and repr(value) not in caplog.text
    caplog.clear()
    macro = build_macro(rec.run_dir / "steps.jsonl", "unserializable")
    assert [step.i for step in load_macro(macro)] == [tap["i"]]
    assert "1" in caplog.text and "omitt" in caplog.text.lower()


@pytest.mark.anyio
@pytest.mark.parametrize("raises", [False, True])
async def test_failed_extension_call_keeps_pre_execution_snapshot(tmp_path, raises):
    phone = fake_device()
    values = ["before", "482913"]
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        if raises:
            with pytest.raises(ValueError):
                async with rec.record_extension("example.run", {"values": values}):
                    values.append("after")
                    raise ValueError("failed")
        else:
            async with rec.record_extension(
                "example.run", {"values": values}
            ) as outcome:
                values.append("after")
                outcome.set_result(False)
    (row,) = rows(rec.run_dir)
    assert row["ok"] is False
    assert row["args"]["arguments"] == {"values": ["before", "482913"]}


@pytest.mark.anyio
async def test_cancelling_recording_preserves_committed_rows(tmp_path: Path) -> None:
    committed = asyncio.Event()
    phone = fake_device()
    rec = ActionRecording(phone, runs_dir=tmp_path)

    async def run() -> None:
        async with rec:
            await phone.tap(1, 2)
            committed.set()
            await asyncio.Future()

    task = asyncio.create_task(run())
    await asyncio.wait_for(committed.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await phone.wait(0)
    assert [(row["action"], row["ok"]) for row in rows(rec.run_dir)] == [("tap", True)]
    assert manifest(rec.run_dir)["status"] == "cancelled"


@pytest.mark.anyio
async def test_screen_recording_links_fresh_evidence_and_does_not_record_reads(
    tmp_path: Path,
) -> None:
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await phone.observe()
        assert not rec.run_dir.exists()
        await phone.tap(10, 20)
    (row,) = rows(rec.run_dir)
    assert row["action"] == "tap"
    assert [call[0] for call in driver.calls] == [
        "get_ui_tree",
        "get_ui_tree",
        "screenshot",
        "tap",
        "get_ui_tree",
        "screenshot",
    ]
    for phase in ("before", "after"):
        assert row[phase] is not None
        assert row["screens"][phase] == {
            "json": f"screens/1.{phase}.json",
            "png": f"screens/1.{phase}.png",
        }
        state = json.loads((rec.run_dir / row["screens"][phase]["json"]).read_text())
        assert state["ui"]["elements"]
        image = (rec.run_dir / row["screens"][phase]["png"]).read_bytes()
        assert image == driver.screenshot_bytes


@pytest.mark.anyio
async def test_core_protected_action_and_screen_pixels_are_still_saved(
    tmp_path: Path,
) -> None:
    phone = fake_device()
    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await phone.type_secret(Secret("credential-canary"))
        await phone.type("scoped-canary")
    first, second = rows(rec.run_dir)
    assert first["action"] == "type_secret" and first["ok"] is True
    assert first["args"] == {"secret": "***", "clear": False, "package": None}
    assert second["args"]["text"] == "scoped-canary"
    for row in (first, second):
        assert row["after"] is not None
        files = row["screens"]["after"]
        assert (rec.run_dir / files["png"]).is_file()
        assert isinstance(
            json.loads((rec.run_dir / files["json"]).read_text())["ui"], dict
        )


@pytest.mark.anyio
@pytest.mark.parametrize("seconds", [0.0, 0.42])
async def test_screen_recording_settles_only_between_dispatch_and_after_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: float
) -> None:
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", str(seconds))
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    sleeps: list[tuple[float, list[str]]] = []

    async def sleep(delay: float) -> None:
        sleeps.append((delay, [call[0] for call in driver.calls]))

    monkeypatch.setattr(
        screen,
        "asyncio",
        SimpleNamespace(sleep=sleep),
    )
    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await phone.tap(1, 2)

    before_settle = ["get_ui_tree", "screenshot", "tap"]
    assert sleeps == ([(seconds, before_settle)] if seconds else [])
    assert [call[0] for call in driver.calls] == [
        *before_settle,
        "get_ui_tree",
        "screenshot",
    ]
    assert [row["action"] for row in rows(rec.run_dir)] == ["tap"]


@pytest.mark.anyio
async def test_explicit_failed_finish_after_first_custom_hook_failure(
    tmp_path: Path,
) -> None:
    class BrokenRecording(ActionRecording):
        async def after_action(self, device: Device, event: ActionEvent) -> None:
            raise LookupError("first post hook failed")

    phone = fake_device()
    async with BrokenRecording(phone, runs_dir=tmp_path) as rec:
        with pytest.raises(ActionHookError):
            await phone.tap(1, 2)
        rec.finish("failed")
    assert rows(rec.run_dir) == []
    assert manifest(rec.run_dir)["status"] == "failed"


@pytest.mark.anyio
async def test_evidence_sink_failure_keeps_committed_rows_and_never_redispatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await phone.tap(1, 1)
        with monkeypatch.context() as patch:

            def fail_write(path: Path, data: bytes) -> int:
                raise OSError("private failure detail")

            patch.setattr(Path, "write_bytes", fail_write)
            with pytest.raises(ActionHookError) as failure:
                await phone.tap(2, 2)
            assert str(failure.value.__cause__) == "Recording sink failed"
            with pytest.raises(ActionHookError):
                await phone.tap(3, 3)
        rec.finish("failed")

    assert [call[1] for call in driver.calls if call[0] == "tap"] == [(1, 1), (2, 2)]
    assert [row["i"] for row in rows(rec.run_dir)] == [1]
    assert manifest(rec.run_dir)["status"] == "failed"


@pytest.mark.anyio
async def test_screen_json_captures_native_values(
    tmp_path: Path,
) -> None:
    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": "example.app"},
            "a11y_tree": [
                {"className": "EditText", "isPassword": True, "text": "prefilled-pass"},
                {"className": "TextView", "text": "prefilled-pass / code 482 913"},
                {"className": "TextView", "text": "code 482 913"},
            ],
        }
    )
    phone = fake_device(driver=driver)
    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await phone.tap(1, 2)
    (row,) = rows(rec.run_dir)
    assert row["before"] is not None and row["after"] is not None
    for evidence in row["screens"].values():
        state = (rec.run_dir / evidence["json"]).read_text()
        assert "prefilled-pass" in state and "482 913" in state
        assert "png" in evidence


def _number_with_message(item):
    page = SimpleNamespace(
        items=[item], pagination=SimpleNamespace(page=1, pages=1, has_next=False)
    )
    sdk = SimpleNamespace(
        numbers=SimpleNamespace(
            messages=SimpleNamespace(list=AsyncMock(return_value=page))
        )
    )
    return AsyncPhoneNumber(sdk, "existing")
