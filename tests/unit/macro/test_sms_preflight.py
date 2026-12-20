"""Paid replay consent through the real CLI and an offline device."""

from importlib import import_module
from unittest.mock import AsyncMock

import pytest
from click import Context
from click.testing import CliRunner
from mobilerun_core import HitlDenied, LocalDevices
from mobilerun_core.domains import CloudDevices

from mobilerun.cli.base import safety
from mobilerun.cli.base.safety import ConsentError
from mobilerun.cli.devices.utils import approval
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.user_config import MobileConfig
from mobilerun.core.extensions import Extension, tool
from mobilerun.macro import MacroOperator
from mobilerun.macro.cli import macro
from mobilerun.macro.cli.replay import run_replay
from tests.support.devices import FakeDriver, fake_device
from tests.support.macro import write_macro


@pytest.mark.parametrize("flags", [(), ("--yes",), None])
def test_replay_only_approves_automatic_portal_setup(monkeypatch, tmp_path, flags):
    driver = FakeDriver(device_id="serial")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path))
    folder = tmp_path / "routine"
    folder.mkdir()
    write_macro(folder, rows=[{"i": 1, "action": "tap", "args": {"x": 10, "y": 20}}])
    monkeypatch.setattr(approval, "is_interactive", lambda: True)
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    monkeypatch.setattr(ConfigLoader, "load", lambda path: MobileConfig())
    requests = []

    async def caller_gate(action, args):
        requests.append((action, args))
        return action == "device.uninstall_app"

    class ReplayWithUninstall(MacroOperator):
        async def _execute(self, device, instruction, **kwargs):
            await device.uninstall_app("example.app")
            return await super()._execute(device, instruction, **kwargs)

    class Core:
        def __init__(self, *, hitl_gate, **kwargs):
            self.gate = hitl_gate
            self.local = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def ensure_portal_ready(self, serial, *, client_version):
            action = "local.ensure_portal_ready"
            args = dict(
                serial=serial,
                package="com.mobilerun.portal",
                client_version=client_version,
                touches_accessibility=True,
                will_install=False,
            )
            assert not await self.gate(action, {**args, "serial": "other"})
            assert await self.gate(action, args)

        async def get(self, serial, **kwargs):
            if flags is not None:
                assert not await self.gate("device.delete_file", {"device_id": serial})
            return fake_device(driver=driver, hitl_gate=self.gate)

    monkeypatch.setattr(
        "mobilerun.cli.devices.utils.connection.device.LocalDevices", Core
    )

    monkeypatch.setattr(import_module("mobilerun.macro.cli.replay"), "LocalSetup", Core)
    if flags is None:
        run_replay(
            ReplayWithUninstall,
            path="routine",
            target="serial",
            device_kind="android",
            delay=0,
            start_from=1,
            max_steps=None,
            debug=False,
            dry_run=False,
            state_timeout=0,
            state_threshold=0.85,
            config_path=None,
            hitl_gate=caller_gate,
            yes=True,
        )
        assert requests == [
            ("device.uninstall_app", {"device_id": "serial", "app_id": "example.app"})
        ]
        assert driver.calls == [
            ("uninstall_app", ("example.app",), {}),
            ("tap", (10, 20), {}),
        ]
    else:
        execute = MacroOperator._execute

        async def verify_strict_gate(operator, device, instruction, **kwargs):
            with pytest.raises(HitlDenied, match="uninstall_app"):
                await device.uninstall_app("example.app")
            return await execute(operator, device, instruction, **kwargs)

        monkeypatch.setattr(MacroOperator, "_execute", verify_strict_gate)
        result = CliRunner().invoke(
            macro, ["replay", "routine", "serial", "--delay", "0", *flags]
        )
        if not flags:
            assert result.exit_code == 1
            assert "not approved" in result.output
            assert driver.calls == []
            prompt.assert_awaited_once()
            return
        assert result.exit_code == 0, (result.output, result.exception)
        assert driver.calls == [("tap", (10, 20), {})]
    prompt.assert_not_awaited()


class Outbox(Extension):
    """Offline provider with the same tool shape as a phone number."""

    role = "phone_number"

    def __init__(self, name):
        super().__init__(name=name)
        self.messages = []

    @tool
    async def send(self, to: str, text: str) -> None:
        """Record the message without sending it."""
        self.messages.append((to, text))


@pytest.fixture
def replay_sms(tmp_path, monkeypatch, request):
    name = getattr(request, "param", "outbox")
    driver = FakeDriver()
    outbox = Outbox(name)
    if name != "outbox":
        outbox.role = None
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path))
    folder = tmp_path / "routine"
    folder.mkdir()
    write_macro(
        folder,
        rows=[
            {"i": 1, "action": "tap", "args": {"x": 10, "y": 20}},
            *[
                {
                    "i": i,
                    "action": "extension_call",
                    "args": {
                        "name": f"{name}.send",
                        "arguments": {"to": "+15550100000", "text": text},
                    },
                }
                for i, text in enumerate(("first", "second"), 2)
            ],
        ],
    )

    monkeypatch.setenv("MOBILERUN_API_KEY", "test")

    async def open_fake(run, target, **kwargs):
        return fake_device(driver=driver)

    def cli_operator(**kwargs):
        return MacroOperator(**(kwargs | {"extensions": [outbox]}))

    monkeypatch.setattr(CloudDevices, "get", open_fake)
    monkeypatch.setattr(
        import_module("mobilerun.macro.cli.replay"), "MacroOperator", cli_operator
    )
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: True)
    confirm = AsyncMock(return_value=False)
    monkeypatch.setattr(safety, "confirm_prompt_async", confirm)

    def invoke(*flags, parent=None, explicit_target=True):
        return CliRunner().invoke(
            macro,
            [
                "replay",
                "routine",
                *(["offline-cloud", "--cloud"] if explicit_target else []),
                "--delay",
                "0",
                *flags,
            ],
            parent=parent,
        )

    return invoke, driver, outbox, confirm


@pytest.mark.parametrize("replay_sms", ["outbox", "sms", "other"], indirect=True)
def test_declining_paid_sms_replays_nothing(replay_sms):
    invoke, device, outbox, confirm = replay_sms
    result = invoke()

    assert result.exit_code == 1, result.output
    assert "Cancelled." in result.output
    confirm.assert_awaited_once_with(
        "Send 2 SMS?\nSMS pricing depends on your account; sending may incur charges.",
        default=True,
    )
    assert device.calls == []
    assert outbox.messages == []


def test_accepting_paid_sms_replays_with_one_prompt(replay_sms):
    invoke, device, outbox, confirm = replay_sms

    async def accept(message, *, default):
        assert device.calls == []
        assert outbox.messages == []
        return True

    confirm.side_effect = accept
    result = invoke()

    assert result.exit_code == 0, result.output
    confirm.assert_awaited_once_with(
        "Send 2 SMS?\nSMS pricing depends on your account; sending may incur charges.",
        default=True,
    )
    assert device.calls == [("tap", (10, 20), {})]
    assert outbox.messages == [("+15550100000", "first"), ("+15550100000", "second")]


def test_yes_replays_paid_sms_without_a_terminal(replay_sms, monkeypatch):
    invoke, device, outbox, confirm = replay_sms
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: False)
    result = invoke("--yes")

    assert result.exit_code == 0, result.output
    confirm.assert_not_awaited()
    assert device.calls == [("tap", (10, 20), {})]
    assert len(outbox.messages) == 2


def test_noninteractive_paid_sms_requires_yes_before_any_step(replay_sms, monkeypatch):
    invoke, device, outbox, confirm = replay_sms
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: False)
    result = invoke()

    assert result.exit_code == 1, result.output
    assert "pass --yes" in result.output
    confirm.assert_not_awaited()
    assert device.calls == []
    assert outbox.messages == []


def test_custom_sms_in_included_mode_still_requires_consent(replay_sms, monkeypatch):
    invoke, device, outbox, confirm = replay_sms
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: False)
    result = invoke()

    assert result.exit_code == 1, result.output
    assert "pass --yes" in result.output
    confirm.assert_not_awaited()
    assert device.calls == []
    assert outbox.messages == []


@pytest.mark.parametrize("interactive", [True, False])
def test_sms_refusal_never_discovers_or_opens_device(
    replay_sms, monkeypatch, interactive
):
    invoke, device, _, _ = replay_sms
    discoveries = AsyncMock(side_effect=AssertionError("unexpected discovery"))
    opened = []

    async def fake_open(run, target, **kwargs):
        opened.append(target)
        return fake_device(driver=device)

    monkeypatch.setattr(LocalDevices, "list", discoveries)
    monkeypatch.setattr(CloudDevices, "get", fake_open)
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: interactive)
    for explicit_target in (True, False):
        result = invoke(explicit_target=explicit_target)
        assert result.exit_code == 1, result.output
        assert ("Cancelled." if interactive else "pass --yes") in result.output
    assert opened == []
    discoveries.assert_not_awaited()


def test_agent_handoff_replay_keeps_the_sms_preflight(replay_sms):
    invoke, device, outbox, confirm = replay_sms
    parent = Context(macro)

    handed_off = []

    def handoff(*, provider, model, **options):
        handed_off.append(True)
        run_replay(MacroOperator, extensions=[outbox], **options)

    parent.meta["macro_agent_handoff"] = handoff
    result = invoke("--on-mismatch", "agent", parent=parent)

    assert result.exit_code == 1, result.output
    assert "Cancelled." in result.output
    confirm.assert_awaited_once()
    assert handed_off == []
    assert device.calls == []
    assert outbox.messages == []


@pytest.mark.parametrize("flags", [(), ("--yes",), ("--on-mismatch", "agent")])
def test_replay_uses_the_recording_checked_before_open(
    replay_sms, monkeypatch, tmp_path, flags
):
    invoke, device, outbox, confirm = replay_sms
    path = tmp_path / "routine" / "v1.jsonl"
    parent = Context(macro)

    def handoff(*, provider, model, **options):
        assert options["path"] == str(path)
        run_replay(MacroOperator, extensions=[outbox], **options)

    parent.meta["macro_agent_handoff"] = handoff

    async def fake_open(run, target, **kwargs):
        replacement = "\n".join(path.read_text().splitlines()[1:]) + "\n"
        path.write_text(replacement)
        (path.parent / "v2.jsonl").write_text(replacement)
        return fake_device(driver=device)

    monkeypatch.setattr(CloudDevices, "get", fake_open)
    result = invoke("--max-steps", "1", *flags, parent=parent)

    assert result.exit_code == 0, result.output
    confirm.assert_not_awaited()
    assert device.calls == [("tap", (10, 20), {})]
    assert outbox.messages == []


def test_replay_without_sms_in_selected_steps_does_not_prompt(replay_sms):
    invoke, device, outbox, confirm = replay_sms
    result = invoke("--max-steps", "1")

    assert result.exit_code == 0, result.output
    confirm.assert_not_awaited()
    assert device.calls == [("tap", (10, 20), {})]
    assert outbox.messages == []


def test_paid_sms_confirmation_counts_only_selected_steps(replay_sms):
    invoke, device, outbox, confirm = replay_sms
    confirm.return_value = True
    result = invoke("--start-from", "3", "--max-steps", "1")

    assert result.exit_code == 0, result.output
    confirm.assert_awaited_once_with(
        "Send 1 SMS?\nSMS pricing depends on your account; sending may incur charges.",
        default=True,
    )
    assert device.calls == []
    assert outbox.messages == [("+15550100000", "second")]


def test_dry_run_with_paid_sms_does_not_prompt_or_replay(replay_sms):
    invoke, device, outbox, confirm = replay_sms
    result = invoke("--dry-run")

    assert result.exit_code == 0, result.output
    assert "extension_call" in result.output
    confirm.assert_not_awaited()
    assert device.calls == []
    assert outbox.messages == []


@pytest.fixture
def direct_replay(replay_sms, monkeypatch):
    _, device, outbox, confirm = replay_sms
    opened = []

    async def fake_open(run, target, **kwargs):
        opened.append(target)
        return fake_device(driver=device)

    monkeypatch.setattr(CloudDevices, "get", fake_open)

    def invoke(**overrides):
        arguments = dict(
            path="routine",
            target="offline-cloud",
            device_kind="cloud",
            delay=0,
            start_from=1,
            max_steps=None,
            debug=False,
            dry_run=False,
            state_timeout=0,
            state_threshold=0.85,
            config_path=None,
        )
        run_replay(MacroOperator, extensions=[outbox], **(arguments | overrides))

    return invoke, opened, outbox, confirm


def test_direct_replay_requires_consent_before_opening(direct_replay, monkeypatch):
    invoke, opened, outbox, confirm = direct_replay
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: False)

    with pytest.raises(ConsentError, match="without confirmation"):
        invoke()

    assert opened == []
    assert outbox.messages == []
    confirm.assert_not_awaited()


def test_direct_replay_accepts_explicit_yes(direct_replay, monkeypatch):
    invoke, opened, outbox, confirm = direct_replay
    monkeypatch.setattr(safety, "can_prompt", lambda _stream: False)

    invoke(yes=True)

    assert len(opened) == 1
    assert len(outbox.messages) == 2
    confirm.assert_not_awaited()


@pytest.mark.parametrize("accept", [True, False])
def test_direct_replay_prompts_for_selected_sms_only(direct_replay, accept):
    invoke, opened, outbox, confirm = direct_replay

    async def answer(message, *, default):
        assert opened == []
        return accept

    confirm.side_effect = answer
    if accept:
        invoke(start_from=3, max_steps=1)
        assert len(opened) == 1
        assert outbox.messages == [("+15550100000", "second")]
    else:
        with pytest.raises(ConsentError, match="Cancelled"):
            invoke(start_from=3, max_steps=1)
        assert opened == []
        assert outbox.messages == []
    confirm.assert_awaited_once_with(
        "Send 1 SMS?\nSMS pricing depends on your account; sending may incur charges.",
        default=True,
    )


@pytest.mark.parametrize("max_steps", [0, 1])
def test_direct_replay_without_selected_sms_does_not_prompt(direct_replay, max_steps):
    invoke, opened, outbox, confirm = direct_replay

    invoke(max_steps=max_steps)

    assert len(opened) == 1
    assert outbox.messages == []
    confirm.assert_not_awaited()


@pytest.mark.parametrize("selection", [{"start_from": 0}, {"max_steps": -1}])
def test_direct_replay_rejects_invalid_range_before_opening(direct_replay, selection):
    invoke, opened, _, confirm = direct_replay

    with pytest.raises(ValueError, match="start_from|max_steps"):
        invoke(**selection)

    assert opened == []
    confirm.assert_not_awaited()


def test_direct_replay_rejects_an_operator_macro_file_override(direct_replay, tmp_path):
    invoke, opened, outbox, confirm = direct_replay
    safe_file = tmp_path / "safe.jsonl"
    safe_file.write_text(
        '{"schema_version":3,"i":1,"action":"wait","args":{"seconds":0}}\n'
    )

    with pytest.raises(ValueError, match="path.*macro_file"):
        invoke(path=str(safe_file), macro_file="routine")

    assert opened == []
    assert outbox.messages == []
    confirm.assert_not_awaited()


@pytest.mark.parametrize("change", ["file", "range"])
def test_agent_handoff_cannot_reuse_consent_for_different_rows(
    replay_sms, tmp_path, change
):
    invoke, device, outbox, confirm = replay_sms
    parent = Context(macro)
    path = tmp_path / "routine" / "v1.jsonl"
    replacement = path.with_name("v2.jsonl")

    def handoff(*, provider, model, **options):
        if change == "file":
            replacement.write_bytes(path.read_bytes())
            options["path"] = str(replacement)
        else:
            options["start_from"] = 3
        run_replay(MacroOperator, extensions=[outbox], **options)

    parent.meta["macro_agent_handoff"] = handoff
    confirm.side_effect = [True, False]
    result = invoke(
        "--on-mismatch", "agent", "--start-from", "2", "--max-steps", "1", parent=parent
    )

    assert result.exit_code == 1, result.output
    assert "Cancelled." in result.output
    assert confirm.await_count == 2
    assert device.calls == []
    assert outbox.messages == []
