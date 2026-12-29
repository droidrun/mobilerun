"""Macro CLI replay, discovery, logging, and privacy contracts."""

import asyncio
import importlib
import json
import logging
import subprocess
import sys
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner
from mobilerun_core import DeviceInfo, LocalDevices, LocalSetup
from mobilerun_core.testing import FakeMailbox

from mobilerun.cli.app import cli
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.connection import discovery
from mobilerun.config.user_config import MobileConfig
from mobilerun.core.extensions import Extension
from mobilerun.core.runs import ActionRecording
from mobilerun.macro import MacroOperator
from mobilerun.macro.builder import build_macro
from mobilerun.macro.cli import macro
from mobilerun.macro.utils import configure_macro_logging
from mobilerun.models.results import ExecutionResult
from tests.support.devices import FakeDriver, fake_device
from tests.support.macro import write_macro

replay_module = importlib.import_module("mobilerun.macro.cli.replay")


@pytest.mark.parametrize("mode", ["no-terminal", "refused", "confirmed", "yes"])
def test_replay_requests_portal_setup_before_connecting(monkeypatch, tmp_path, mode):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))

    async def record_element_tap():
        async with fake_device() as phone:
            state = await phone.observe()
            async with ActionRecording(phone, runs_dir=tmp_path) as recording:
                await phone.tap_element(state.elements[0])
        return build_macro(recording.run_dir / "steps.jsonl", "element-tap")

    path = asyncio.run(record_element_tap())
    events = []
    driver = FakeDriver()

    async def setup(serial, *, client_version):
        events.append(("setup", serial))

    async def connect(serial, **kwargs):
        events.append(("connect", serial))
        return fake_device(driver=driver)

    async def confirm(message, *, default):
        assert events == []
        return mode == "confirmed"

    monkeypatch.setattr(LocalSetup, "ensure_portal_ready", AsyncMock(side_effect=setup))
    monkeypatch.setattr(LocalDevices, "get", AsyncMock(side_effect=connect))
    monkeypatch.setattr(
        approval, "is_interactive", lambda: mode in {"refused", "confirmed"}
    )
    prompt = AsyncMock(side_effect=confirm)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)

    args = ["replay", str(path), "serial"]
    if mode == "yes":
        args.append("--yes")
    result = CliRunner().invoke(macro, args)
    if mode in {"refused", "confirmed"}:
        prompt.assert_awaited_once_with(
            "Approve local ensure portal ready?", default=False
        )
    else:
        prompt.assert_not_awaited()
    if mode in {"refused", "no-terminal"}:
        reason = (
            "not approved"
            if mode == "refused"
            else ("local ensure portal ready requires interactive approval; pass --yes")
        )
        assert result.exit_code == 1, (result.output, result.exception)
        assert result.stderr == f"Error: {reason}\n"
        assert events == []
        assert driver.calls == []
    else:
        assert result.exit_code == 0, (result.output, result.exception)
        assert events == [("setup", "serial"), ("connect", "serial")]
        assert driver.calls == [("tap", (20, 30), {})]


def test_macro_group_exposes_list_and_replay():

    result = CliRunner().invoke(macro, ["--help"])
    assert result.exit_code == 0
    assert "list" in result.output
    assert "replay" in result.output


def test_macro_replay_discovery_and_exclusive_flags(tmp_path, monkeypatch):

    monkeypatch.setattr(replay_module, "is_interactive", lambda: True)
    path = write_macro(tmp_path)
    runner = CliRunner()
    missing = runner.invoke(macro, ["replay", str(path)])
    assert missing.exit_code == 1
    assert "No devices found." in missing.output
    multiple = runner.invoke(
        macro, ["replay", str(path), "target", "--android", "--ios"]
    )
    assert multiple.exit_code == 2
    assert "Choose at most one device type flag" in multiple.output


def fake_device_factory(monkeypatch):
    driver = FakeDriver()
    targets = []

    async def create(run, target, **kwargs):
        targets.append(target)
        return fake_device(driver=driver)

    monkeypatch.setattr(LocalDevices, "get", create)
    config = MobileConfig()
    config.device.auto_setup = False
    monkeypatch.setattr(replay_module.ConfigLoader, "load", lambda *args: config)
    return driver, targets


def test_macro_cli_replays_on_selected_device(monkeypatch, tmp_path):

    device, targets = fake_device_factory(monkeypatch)
    result = CliRunner().invoke(
        cli, ["macro", "replay", str(write_macro(tmp_path)), "serial", "--delay", "0"]
    )
    assert result.exit_code == 0, result.output
    assert device.calls == [("tap", (10, 20), {})]
    assert targets == ["serial"]


@pytest.mark.parametrize("flag", ["--mask", "--mask-recording"])
def test_replay_refuses_unheld_credential_before_tap(monkeypatch, tmp_path, flag):
    from mobilerun_sdk.sdk import AsyncCredential

    driver, _ = fake_device_factory(monkeypatch)

    def handoff(*, provider, model, mask=False, mask_recording=False, **options):
        replay_module.run_replay(
            MacroOperator, extensions=[AsyncCredential(None, "app", "login")], **options
        )

    monkeypatch.setattr("mobilerun.cli.app._run_agent_macro", handoff)
    result = CliRunner().invoke(
        cli,
        [
            "macro",
            "replay",
            str(write_macro(tmp_path)),
            "serial",
            "--on-mismatch",
            "agent",
            flag,
        ],
    )
    assert result.exit_code == 1
    assert "Error:" in result.output and "DictCredentials" in result.output
    assert driver.calls == []


def test_macro_cli_mismatch_exits_nonzero_without_action(monkeypatch, tmp_path):

    device, _ = fake_device_factory(monkeypatch)
    result = CliRunner().invoke(
        cli,
        [
            "macro",
            "replay",
            str(write_macro(tmp_path, True)),
            "serial",
            "--state-timeout",
            "0",
        ],
    )
    assert result.exit_code == 1
    assert "mismatch at step 1 (before)" in result.output
    assert not any(call[0] == "tap" for call in device.calls)


def test_dry_run_does_not_connect(monkeypatch, tmp_path):

    device, targets = fake_device_factory(monkeypatch)
    result = CliRunner().invoke(
        cli, ["macro", "replay", str(write_macro(tmp_path)), "serial", "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "tap" in result.output
    assert targets == []
    assert device.calls == []


def test_versioned_targets_list_and_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path))
    folder = tmp_path / "routine"
    folder.mkdir()
    pin = write_macro(folder)
    current = folder / "v10.jsonl"
    current.write_text(
        '{"schema_version":3,"i":3,"action":"tap","args":{"x":11,"y":20}}\n'
        '{"schema_version":3,"i":8,"action":"wait","args":{"seconds":0}}\n'
    )
    (folder / "v2.jsonl").write_text(pin.read_text())
    (tmp_path / "other").mkdir()
    runner = CliRunner()
    listing = runner.invoke(macro, ["list", "--json"])
    assert listing.exit_code == 0, listing.output
    assert json.loads(listing.output) == [
        {"name": "routine", "version": "v10.jsonl", "actions": 2}
    ]
    for target in ("routine", str(folder), str(current)):
        result = runner.invoke(
            macro, ["replay", target, "--dry-run", "--start-from", "2"]
        )
        assert result.exit_code == 0, result.output
        assert result.output == "8: wait seconds=0\n"
    result = runner.invoke(macro, ["replay", str(pin), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert result.output == "1: tap x=10 y=20\n"


@pytest.mark.parametrize("flags", [[], ["--yes"], ["--on-mismatch", "agent"]])
def test_invalid_macro_fails_before_device_discovery(tmp_path, monkeypatch, flags):
    discovery = AsyncMock(side_effect=AssertionError("must not discover"))
    monkeypatch.setattr(LocalDevices, "list", discovery)
    path = tmp_path / "v1.jsonl"
    path.write_text("not a macro\n")
    result = CliRunner().invoke(macro, ["replay", str(path), *flags])
    assert result.exit_code == 1
    assert "Invalid JSONL row 1" in result.output
    discovery.assert_not_awaited()


def test_adb_failure_does_not_hide_cloud_devices(monkeypatch):
    from tests.support.devices import inventory_rows

    monkeypatch.setenv("MOBILERUN_API_KEY", "test")
    monkeypatch.setattr(
        LocalDevices,
        "list",
        inventory_rows(AsyncMock(side_effect=RuntimeError("adb unavailable"))),
    )
    monkeypatch.setattr(
        "mobilerun_core.domains.CloudDevices.list",
        inventory_rows(
            AsyncMock(
                return_value=[
                    DeviceInfo(
                        "cloud-id", "cloud", "android", name="phone", state="ready"
                    )
                ]
            )
        ),
    )
    devices = asyncio.run(discovery.discover_devices())
    assert [d.id for d in devices] == ["cloud-id"]


def test_macro_dry_run_never_discovers_device(monkeypatch, tmp_path):

    discovery = AsyncMock(side_effect=AssertionError("must not discover"))
    monkeypatch.setattr(LocalDevices, "list", discovery)
    path = write_macro(
        tmp_path, rows=[{"i": 1, "action": "wait", "args": {"seconds": 0}}]
    )
    result = CliRunner().invoke(macro, ["replay", str(path), "--dry-run"])
    assert result.exit_code == 0, repr(result.exception)
    assert "wait" in result.output
    discovery.assert_not_called()


def test_replay_flags_are_accepted_in_dry_run(tmp_path):

    path = write_macro(tmp_path)
    result = CliRunner().invoke(
        macro,
        [
            "replay",
            str(path),
            "-d",
            "serial",
            "--on-mismatch",
            "agent",
            "--provider",
            "OpenAI",
            "--model",
            "foo",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output


def test_macro_module_entrypoint():

    result = subprocess.run(
        [sys.executable, "-m", "mobilerun.macro", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "replay" in result.stdout


@pytest.mark.parametrize("success, exit_code, reports", [(True, 0, 1), (False, 1, 0)])
def test_replay_config_reaches_device_connection(
    monkeypatch, tmp_path, success, exit_code, reports
):
    report = Mock()
    monkeypatch.setattr(replay_module, "report_device_command", report)

    config = MobileConfig()
    config.device.use_tcp = True
    config.device.auto_setup = False
    monkeypatch.setattr(replay_module.ConfigLoader, "load", lambda *args: config)
    connect = AsyncMock(return_value=fake_device())
    setup = AsyncMock(side_effect=AssertionError("Portal auto-setup is disabled"))
    monkeypatch.setattr(LocalDevices, "get", connect)
    monkeypatch.setattr(LocalSetup, "ensure_portal_ready", setup)
    monkeypatch.setattr(
        replay_module.MacroOperator,
        "do",
        AsyncMock(return_value=ExecutionResult(success=success, device="fake")),
    )
    path = write_macro(tmp_path)
    result = CliRunner().invoke(macro, ["replay", str(path), "-d", "serial"])
    assert result.exit_code == exit_code, repr(result.exception)
    assert report.call_count == reports
    if reports:
        report.assert_called_once_with(connect.return_value)
    connect.assert_awaited_once_with(
        "serial", backend="local-android-adb", use_tcp=True, portal_mode="auto"
    )
    setup.assert_not_awaited()


def test_macro_agent_handoff_accepts_injected_runner(tmp_path):

    path = write_macro(tmp_path)
    received = []
    result = CliRunner().invoke(
        macro,
        ["replay", str(path), "--device", "serial", "--on-mismatch", "agent"],
        # Click children share metadata with their parent context.
        parent=click.Context(macro),
    )
    assert result.exit_code == 2
    assert "mobilerun macro replay" in result.output

    parent = click.Context(macro)
    parent.meta["macro_agent_handoff"] = lambda **kwargs: received.append(kwargs)
    result = CliRunner().invoke(
        macro,
        ["replay", str(path), "--device", "serial", "--on-mismatch", "agent"],
        parent=parent,
    )
    assert result.exit_code == 0, result.output
    assert received[0]["target"] == "serial"
    assert received[0]["path"] == str(path)


def test_preview_shows_coordinates_without_snapshot_or_payload(tmp_path):
    secret = "PRIVATE-UI-TEXT" * 1000
    rows = [
        {
            "i": 1,
            "action": "tap",
            "args": {"x": 10, "y": 20},
            "before": {"app": secret, "activity": None, "elements": []},
            "note": secret,
        },
        {"i": 2, "action": "type", "args": {"text": secret}},
        {
            "i": 3,
            "action": "extension_call",
            "args": {"name": "vault.action", "arguments": {"password": secret}},
        },
    ]
    path = write_macro(tmp_path, rows=rows)
    result = CliRunner().invoke(macro, ["replay", str(path), "--dry-run"])
    assert result.exit_code == 0, result.exception
    assert "PRIVATE-UI-TEXT" not in result.output
    assert "1: tap x=10 y=20" in result.output
    assert "type" in result.output
    assert "extension_call" in result.output
    assert len(result.output) < 200


def test_macro_logging_uses_debug_format_when_requested(monkeypatch, capsys):

    # Isolate changes to the shared named logger from other CLI tests.
    logger = logging.getLogger("mobilerun-macro")
    level = logger.level
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", False)
    try:
        configured = configure_macro_logging(debug=True)
        assert configured.level == logging.DEBUG
        configured.info("hello")
        assert capsys.readouterr().err == "INFO mobilerun-macro hello\n"
    finally:
        logger.setLevel(level)


@pytest.mark.parametrize("source", ["file", "mapping"])
def test_cli_replays_legacy_reference_with_core_credentials(
    source, monkeypatch, tmp_path
):
    driver, targets = fake_device_factory(monkeypatch)
    config = MobileConfig()
    config.device.auto_setup = False
    if source == "file":
        path = tmp_path / "credentials.yaml"
        path.write_text("login: synthetic-fixture\n")
        path.chmod(0o600)
        config.credentials = {"enabled": True, "file_path": str(path)}
    else:
        config.credentials = {"login": "synthetic-fixture"}
    monkeypatch.setattr(replay_module.ConfigLoader, "load", lambda *args: config)
    path = write_macro(
        tmp_path,
        rows=[
            {
                "i": 1,
                "action": "extension_call",
                "args": {"name": "vault.type_secret", "arguments": {"name": "login"}},
            }
        ],
    )
    result = CliRunner().invoke(macro, ["replay", str(path), "-d", "serial"])
    assert result.exit_code == 0, repr(result.exception)
    assert targets == ["serial"]
    assert [args for name, args, _ in driver.calls if name == "input_text"] == [
        ("synthetic-fixture",)
    ]
    assert "synthetic-fixture" not in result.output


@pytest.fixture
def replay_with_configured_login(monkeypatch, tmp_path):
    fake_device_factory(monkeypatch)
    config = MobileConfig()
    config.device.auto_setup = False
    config.credentials = {"login": "synthetic-fixture"}
    monkeypatch.setattr(replay_module.ConfigLoader, "load", lambda *args: config)

    def replay(extensions):
        selection = Mock()

        def operator(*, tools=None, **options):
            selection(tools)
            return MacroOperator(tools=tools, **options)

        replay_module.run_replay(
            operator,
            path=str(write_macro(tmp_path)),
            target="serial",
            delay=0,
            start_from=1,
            max_steps=None,
            debug=False,
            dry_run=False,
            state_timeout=0,
            state_threshold=0,
            config_path=None,
            extensions=extensions,
        )
        return selection.call_args.args[0]

    return replay


def test_replay_appends_configured_login_after_classic_extensions(
    replay_with_configured_login,
):
    classic = [Extension(name="first"), Extension(name="second")]
    selected = replay_with_configured_login(classic.copy())
    assert selected[:-1] == classic
    assert selected[-1].id == "/login"


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param([], id="empty"),
        pytest.param([FakeMailbox()], id="domain"),
        pytest.param([FakeMailbox().wait_for_otp], id="method"),
        pytest.param([Extension(), FakeMailbox()], id="mixed"),
    ],
)
def test_explicit_replay_selections_exclude_configured_login(
    replay_with_configured_login, selection
):
    assert replay_with_configured_login(selection.copy()) == selection
