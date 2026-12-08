import asyncio
import json
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import (
    ActionEvent,
    ActionHookError,
    ActionHooksAlreadyInstalledError,
    AsyncDevice,
    HitlDenied,
    Secret,
    Socks5Proxy,
    UnsupportedOperation,
)
from pydantic import BaseModel

from mobilerun.clients.cloud.resources import mailboxes, numbers
from mobilerun.core.extensions import Extension, compile_tools, function
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.core.runs import (
    ActionRecording,
    ScreenRecording,
    recording_scope,
    screen,
)
from mobilerun.macro import build_macro
from mobilerun.macro.builder import load_macro
from mobilerun.macro.errors import MacroError
from mobilerun.macro.player import MacroPlayer
from mobilerun.models import SmsMessage
from mobilerun.utils.redaction import redact, secret_scope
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


@pytest.fixture
def mailbox_with_code(monkeypatch: pytest.MonkeyPatch) -> CloudMailbox:
    monkeypatch.setattr(
        mailboxes.Mailboxes,
        "otp",
        AsyncMock(return_value=SimpleNamespace(data=SimpleNamespace(code="761823"))),
    )
    return CloudMailbox("existing")


@pytest.mark.anyio
@pytest.mark.parametrize("channel", ["email", "sms"])
async def test_verification_code_is_masked_and_not_replayed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mailbox_with_code: CloudMailbox,
    channel: str,
) -> None:
    canary = "761823"
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    message = numbers.MessageItem.model_validate(
        {
            "id": "sms",
            "direction": "inbound",
            "body": f"Your code is {canary}",
            "status": "received",
            "createdAt": datetime.now(UTC),
            "occurredAt": datetime.now(UTC),
        }
    )
    monkeypatch.setattr(numbers.Numbers, "messages", AsyncMock(return_value=[message]))
    resource = mailbox_with_code if channel == "email" else CloudPhoneNumber("existing")

    phone = fake_device()
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        await phone.tap(1, 2)
        await phone.type(await resource.wait_for_code())
    assert_absent_from_run(rec.run_dir, canary)
    _, typed = rows(rec.run_dir)
    assert typed["ok"] and typed["args"]["text"] == "***"
    macro = build_macro(rec.run_dir / "steps.jsonl", "tap-only")
    assert [(step.i, step.action.name) for step in load_macro(macro)] == [(1, "tap")]


@pytest.mark.anyio
async def test_recording_masks_code_in_mapped_message(tmp_path, monkeypatch):
    canary = "761823"
    item = SimpleNamespace(
        id="sms",
        direction="inbound",
        body=f"Your code is {canary}",
        peer_number=None,
        detected_sender=None,
        status="received",
        occurred_at=datetime.now(UTC),
    )
    monkeypatch.setattr(numbers.Numbers, "messages", AsyncMock(return_value=[item]))
    number = CloudPhoneNumber("existing")
    phone = fake_device()
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        (message,) = await number.messages()
        assert isinstance(message, SmsMessage)
        await phone.type(canary)
    assert_absent_from_run(rec.run_dir, canary)
    assert rows(rec.run_dir)[0]["args"]["text"] == "***"


@pytest.mark.anyio
async def test_code_read_updates_all_recordings_in_context_but_not_another_task(
    tmp_path: Path, mailbox_with_code: CloudMailbox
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
        with secret_scope("outer-mask"):
            async with ActionRecording(first, runs_dir=tmp_path) as outer:
                async with ActionRecording(second, runs_dir=tmp_path) as inner:
                    with secret_scope("temporary-mask"):
                        code = await mailbox_with_code.wait_for_code()
                    read_ready.set()
                    await second.type(f"code: {code}")
                await first.type(code)
                await first.type("outer-mask")
            assert redact("outer-mask") == "***"
            assert redact(code) != "***"
        unrelated = await other_task
    finally:
        if not other_task.done():
            other_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await other_task

    for rec in (outer, inner):
        assert_absent_from_run(rec.run_dir, "761823")
        assert_absent_from_run(rec.run_dir, "outer-mask")
        assert rows(rec.run_dir)[0]["args"]["text"] == "***"
    if rows(unrelated.run_dir)[0]["args"]["text"] != "761823":
        pytest.fail("An unrelated recording changed ordinary text", pytrace=False)


@pytest.mark.anyio
async def test_clipboard_payload_is_masked_and_taints_screen_evidence(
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
    assert row["after"] is None
    state = json.loads((rec.run_dir / row["screens"]["after"]["json"]).read_text())
    assert state["ui"] == "***"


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
    assert all(row["schema_version"] == 2 and row["screens"] is None for row in written)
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
    assert manifest(rec.run_dir)["schema_version"] == 2
    assert manifest(rec.run_dir)["status"] == "succeeded"


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False], ids=["succeeded", "denied"])
async def test_only_successful_element_taps_are_replayable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approved: bool
) -> None:
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    driver = FakeDriver()
    async with fake_device(driver=driver, hitl_gate=lambda *_: approved) as phone:
        observation = await phone.observe()
        assert observation.elements is not None
        (element,) = observation.elements
        async with ActionRecording(phone, runs_dir=tmp_path) as rec:
            if approved:
                await phone.tap_element(element)
            else:
                with pytest.raises(HitlDenied):
                    await phone.tap_element(element)

    (row,) = rows(rec.run_dir)
    steps_path = rec.run_dir / "steps.jsonl"
    taps = [call for call in driver.calls if call[0] == "tap"]
    assert row["schema_version"] == 2
    assert row["result"] is None
    if not approved:
        assert row["action"] == "tap_element"
        assert row["args"] == {"element": "***"}
        assert row["ok"] is False and row["error"] == "HitlDenied"
        assert taps == []
        with pytest.raises(MacroError, match="No replayable steps"):
            build_macro(steps_path, "element-tap")
        return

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
        async def after_action(self, device: AsyncDevice, event: ActionEvent) -> None:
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
async def test_extension_call_suppresses_nested_rows_and_redacts_args(
    tmp_path: Path,
) -> None:
    phone = fake_device()
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        rec.redactor.remember_codes("482913")
        async with rec.extension_call(
            "mail.confirm", {"text": "code: 482 913"}
        ) as outcome:
            await asyncio.create_task(phone.tap(1, 2))
            async with rec.extension_call("mail.helper", {}):
                await phone.wait(0)
            outcome.set_result("do not persist this service response")
        with pytest.raises(ValueError), recording_scope(enabled=False):
            async with rec.extension_call("mail.suppressed", {}):
                raise ValueError("not persisted")
        await phone.tap(3, 4)
    written = rows(rec.run_dir)
    assert [row["action"] for row in written] == ["extension_call", "tap"]
    assert written[0]["args"] == {"name": "mail.confirm", "arguments": {"text": "***"}}
    assert written[0]["result"] is None


@pytest.mark.anyio
async def test_sensitive_tool_records_no_nested_input(tmp_path):
    phone = fake_device()

    class Form(Extension):
        @function(sensitive_parameters=("text",))
        async def fill(self, text: str) -> None:
            await phone.type(text)
            await phone.tap(1, 2)

    (tool,) = compile_tools([Form(name="form")])
    canary = "sensitive-tool-input"
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        async with rec.extension_call(tool.canonical_name, {"text": "***"}):
            await tool.invoke({"text": canary})
        assert rec.redactor.sensitive_ui
    (row,) = rows(rec.run_dir)
    assert row["action"] == "extension_call"
    assert_absent_from_run(rec.run_dir, canary)


@pytest.mark.anyio
async def test_extension_call_snapshots_typed_arguments_before_execution(tmp_path):
    class Mode(Enum):
        FAST = "fast"

    class Options(BaseModel):
        names: list[str]

    options = Options(names=["before"])
    async with ActionRecording(fake_device(), runs_dir=tmp_path) as rec:
        async with rec.extension_call(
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
    tmp_path, monkeypatch, circular
):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    if circular:
        value = []
        value.append(value)
    else:
        value = b"\xff"

    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        async with rec.extension_call("example.run", {"value": value, "label": "keep"}):
            await phone.tap(1, 2)

    assert driver.calls == [("tap", (1, 2), {})]
    (row,) = rows(rec.run_dir)
    assert row["action"] == "extension_call" and row["ok"]
    assert row["args"]["arguments"] == (
        "***" if circular else {"value": "***", "label": "keep"}
    )
    with pytest.raises(MacroError, match="No replayable steps"):
        build_macro(rec.run_dir / "steps.jsonl", "unserializable")


@pytest.mark.anyio
@pytest.mark.parametrize("raises", [False, True])
async def test_failed_extension_call_keeps_redacted_pre_execution_snapshot(
    tmp_path, raises
):
    phone = fake_device()
    values = ["before", "482913"]
    async with ActionRecording(phone, runs_dir=tmp_path) as rec:
        rec.redactor.remember_codes("482913")
        if raises:
            with pytest.raises(ValueError):
                async with rec.extension_call("example.run", {"values": values}):
                    values.append("after")
                    raise ValueError("failed")
        else:
            async with rec.extension_call("example.run", {"values": values}) as outcome:
                values.append("after")
                outcome.set_result(False)
    (row,) = rows(rec.run_dir)
    assert row["ok"] is False
    assert row["args"]["arguments"] == {"values": ["before", "***"]}


@pytest.mark.anyio
async def test_cancelling_recording_preserves_committed_rows(tmp_path: Path) -> None:
    committed = asyncio.Event()
    phone = fake_device()
    rec = ActionRecording(phone, runs_dir=tmp_path)
    rec.redactor.remember_sensitive("cancel-canary")

    async def run() -> None:
        try:
            async with rec:
                await phone.tap(1, 2)
                committed.set()
                assert redact("cancel-canary") == "***"
                await asyncio.Future()
        finally:
            assert redact("cancel-canary") != "***"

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
async def test_secret_is_masked_and_screen_pixels_are_still_saved(
    tmp_path: Path,
) -> None:
    phone = fake_device()
    async with ScreenRecording(phone, runs_dir=tmp_path) as rec:
        await phone.type_secret(Secret("credential-canary"))
        with secret_scope("scoped-canary"):
            await phone.type("scoped-canary")
    first, second = rows(rec.run_dir)
    assert first["action"] == "type_secret" and first["ok"] is True
    assert first["args"] == {"secret": "***", "clear": False}
    assert second["args"]["text"] == "***"
    for row in (first, second):
        assert row["after"] is None
        files = row["screens"]["after"]
        assert (rec.run_dir / files["png"]).is_file()
        assert json.loads((rec.run_dir / files["json"]).read_text())["ui"] == "***"
    assert "canary" not in (rec.run_dir / "steps.jsonl").read_text()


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
        async def after_action(self, device: AsyncDevice, event: ActionEvent) -> None:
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
async def test_screen_json_redacts_known_codes_and_secure_values(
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
        rec.redactor.remember_codes("482913")
        await phone.tap(1, 2)
    (row,) = rows(rec.run_dir)
    assert row["before"] is None and row["after"] is None
    for evidence in row["screens"].values():
        state = (rec.run_dir / evidence["json"]).read_text()
        assert "prefilled-pass" not in state and "482 913" not in state
        assert "***" in state
        assert (rec.run_dir / evidence["png"]).read_bytes() == driver.screenshot_bytes
