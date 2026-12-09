"""Doctor diagnostics, opt-in repairs, and read-only Portal transport checks."""

import importlib
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import (
    AsyncMobilerun,
    DiagnosticResult,
    PortalRelease,
    PortalUnavailable,
    SetupResult,
)

from mobilerun.cli.app import cli
from mobilerun.cli.base.prompts import SelectChoice
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.doctor import doctor
from mobilerun.clients.cloud.transport import client as cloud_transport
from tests.support.doctor import checks as checks

doctor_module = importlib.import_module("mobilerun.cli.doctor")


def test_doctor_passes_flags_to_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    run = AsyncMock()
    monkeypatch.setattr(doctor_module, "run_doctor", run)
    result = CliRunner().invoke(doctor, ["emulator-5554", "--debug"])
    assert result.exit_code == 0, result.output
    run.assert_awaited_once_with(ANY, "emulator-5554", True, fix=False)


def test_doctor_portal_http_android_runs_local_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = AsyncMock()
    monkeypatch.setattr(doctor_module, "run_doctor", run)
    result = CliRunner().invoke(doctor, ["http://127.0.0.1:8080"])
    assert result.exit_code == 0, result.output
    assert " ".join(result.output.split()) == (
        "! doctor: device checks for Portal HTTP targets aren't supported yet; ran local checks"
    )
    run.assert_awaited_once_with(ANY, None, False, fix=False)


def test_doctor_rejects_multiple_targets() -> None:
    result = CliRunner().invoke(doctor, ["serial", "other"])
    assert result.exit_code == 2
    assert "unexpected extra argument" in result.output


def test_cloud_id_runs_local_checks_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = AsyncMock()
    monkeypatch.setattr(doctor_module, "run_doctor", run)
    result = CliRunner().invoke(doctor, ["11111111-1111-1111-1111-111111111111"])
    assert result.exit_code == 0, result.output
    assert (
        "doctor: device checks support Android only; ran local checks" in result.output
    )
    run.assert_awaited_once_with(ANY, None, False, fix=False)


def test_doctor_no_target_only_runs_adb_check_even_with_an_environment_serial(
    checks: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANDROID_SERIAL", "ignored-serial")
    monkeypatch.setattr(
        AsyncMobilerun,
        "list_devices",
        AsyncMock(side_effect=AssertionError("discovery")),
    )
    result = CliRunner().invoke(cli, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "skipping device checks" in result.output
    checks.diagnostic.assert_awaited_once()
    assert checks.diagnostic.call_args.kwargs["checks"] == ("ADB",)


def test_all_checks_pass_in_display_order(checks: SimpleNamespace) -> None:
    result = CliRunner().invoke(cli, ["doctor", "serial"])
    assert result.exit_code == 0, result.output
    expected = [
        "ADB: found, 1 device(s)",
        "Device: serial (online)",
        "Portal: installed",
        "Portal Version: v0.7.1 (pinned",
        "Accessibility: enabled",
        "Content Provider: reachable",
        "State (content): a11y_tree",
        "Screenshot (content): ok (2 KB)",
        "TCP Mode: localhost:17425",
        "State (tcp): a11y_tree",
        "Screenshot (tcp): ok (2 KB)",
        "Keyboard: available",
        "All checks passed.",
    ]
    positions = [result.output.index(text) for text in expected]
    assert positions == sorted(positions)
    assert all(
        not call.kwargs.get("allow_changes", False)
        for call in checks.diagnostic.call_args_list
    )


@pytest.mark.parametrize(
    "check,status,facts,expected,exit_code",
    [
        (
            "Device",
            "fail",
            {"state": "unauthorized"},
            "serial (state: unauthorized)",
            1,
        ),
        ("Device", "fail", {"state": "offline"}, "serial (state: offline)", 1),
        ("Device", "fail", {"state": "unavailable"}, "no device connected", 1),
        ("Portal Installed", "fail", {"installed": False}, "Portal: not installed", 1),
        ("Portal Version", "warn", {}, "could not read version", 0),
        ("Accessibility", "fail", {"enabled": False}, "Accessibility: not enabled", 1),
        ("Content Provider", "fail", {}, "Content Provider: invalid response", 1),
        (
            "State (content)",
            "fail",
            {"missing_keys": ("phone_state",)},
            "missing: phone_state",
            1,
        ),
        ("Screenshot (content)", "fail", {}, "Screenshot (content): capture failed", 1),
        ("State (tcp)", "fail", {}, "State (tcp): invalid response", 1),
        ("Screenshot (tcp)", "fail", {}, "Screenshot (tcp): capture failed", 1),
        ("Keyboard", "warn", {"available": False}, "Keyboard: not listed", 0),
    ],
)
def test_doctor_check_statuses_and_exit_codes(
    checks: SimpleNamespace,
    check: str,
    status: str,
    facts: dict[str, object],
    expected: str,
    exit_code: int,
) -> None:
    checks.normal[check] = DiagnosticResult(check, status, facts)
    result = CliRunner().invoke(cli, ["doctor", "serial"])
    assert result.exit_code == exit_code, (result.output, result.exception)
    assert expected in " ".join(result.output.split())
    checks.setup.assert_not_awaited()
    checks.accessibility.assert_not_awaited()


@pytest.mark.parametrize(
    "facts,exit_code,message,summary",
    [
        (
            {"failure": "no_forward", "forward_port": None},
            0,
            "no existing port forward; use doctor --fix",
            "1 warning",
        ),
        (
            {"failure": "unreachable", "forward_port": 17425},
            1,
            "ping failed",
            "1 issue",
        ),
        (
            {"failure": "bad_status", "forward_port": 17425, "http_status": 503},
            1,
            "ping returned 503",
            "1 issue",
        ),
    ],
)
def test_unavailable_tcp_skips_tcp_children(
    checks: SimpleNamespace,
    facts: dict[str, object],
    exit_code: int,
    message: str,
    summary: str,
) -> None:
    checks.normal["TCP Mode"] = DiagnosticResult(
        "TCP Mode", "warn", facts, "private-payload"
    )
    for name in ("State (tcp)", "Screenshot (tcp)"):
        checks.normal[name] = DiagnosticResult(
            name, "warn", {"transport": "tcp"}, "private-payload"
        )
    result = CliRunner().invoke(cli, ["doctor", "serial", "--debug"])
    assert result.exit_code == exit_code, result.output
    assert f"TCP Mode: {message}" in " ".join(result.output.split())
    assert "State (tcp)" not in result.output
    assert "Screenshot (tcp)" not in result.output
    assert summary in result.output
    assert "private-payload" not in result.output


@pytest.mark.parametrize(
    "status,facts,message,detail,exit_code",
    [
        (
            "pass",
            {"count": 1, "executable_path": "/opt/android/adb", "failure": None},
            "found, 1 device(s)",
            "/opt/android/adb",
            0,
        ),
        (
            "fail",
            {"executable_path": None, "failure": "missing_executable"},
            "adb not found in PATH",
            "Install Android SDK Platform Tools",
            1,
        ),
        (
            "fail",
            {"executable_path": "/opt/android/adb", "failure": "server_error"},
            "adb found but server error",
            "/opt/android/adb",
            1,
        ),
    ],
)
def test_doctor_adb_uses_typed_facts(
    checks: SimpleNamespace,
    status: str,
    facts: dict[str, object],
    message: str,
    detail: str,
    exit_code: int,
) -> None:
    checks.normal["ADB"] = DiagnosticResult("ADB", status, facts, "private-payload")
    result = CliRunner().invoke(cli, ["doctor", "serial", "--debug"])
    assert result.exit_code == exit_code, result.output
    assert f"ADB: {message}" in result.output
    assert detail in result.output
    assert "private-payload" not in result.output


@pytest.mark.parametrize(
    "release,expected",
    [(PortalRelease("0.8.1", None), "latest: 0.8.1"), (None, "expected 0.7.2")],
)
def test_older_portal_checks_latest_release(
    checks: SimpleNamespace, release: PortalRelease | None, expected: str
) -> None:
    checks.normal["Portal Version"] = DiagnosticResult(
        "Portal Version",
        "warn",
        {"installed": "0.7.1-dev", "compatible": "0.7.2", "mapping_fetched": True},
    )
    if release is None:
        checks.release.side_effect = PortalUnavailable("unavailable")
    else:
        checks.release.side_effect = None
        checks.release.return_value = release
    result = CliRunner().invoke(cli, ["doctor", "serial"])
    assert result.exit_code == 0, result.output
    assert expected in result.output
    checks.release.assert_awaited_once()


def test_doctor_fix_installs_and_rechecks(checks: SimpleNamespace, monkeypatch) -> None:
    checks.normal["Portal Installed"] = DiagnosticResult(
        "Portal Installed", "fail", {"installed": False}
    )

    gates = []

    class ProbeClient(AsyncMobilerun):
        def __init__(self, *, hitl_gate, **kwargs):
            super().__init__(hitl_gate=hitl_gate, **kwargs)
            gates.append(hitl_gate)

    monkeypatch.setattr(selection, "AsyncMobilerun", ProbeClient)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", ProbeClient)
    monkeypatch.setattr(approval, "is_interactive", lambda: False)

    async def repair(serial: str, **options: object) -> SetupResult:
        details = dict(
            serial=serial,
            **options,
            apk_path=None,
            latest=False,
            uninstall=True,
            package="com.mobilerun.portal",
            will_install=True,
            touches_accessibility=True,
            portal_version="0.7.1",
            selected_version="0.7.1",
            source="github.com",
        )
        gate = gates[-1]
        assert await gate("local.setup_portal", details)
        checks.normal["Portal Installed"] = DiagnosticResult(
            "Portal Installed", "pass", {"installed": True}
        )
        return SetupResult(True, serial, "setup_portal")

    checks.setup.side_effect = repair
    refused = CliRunner().invoke(cli, ["doctor", "serial", "--fix"])
    assert refused.exit_code == 1
    assert "pass --yes" in refused.output
    checks.setup.reset_mock()
    result = CliRunner().invoke(cli, ["doctor", "serial", "--fix", "--yes"])
    assert result.exit_code == 0, (result.output, result.exception)
    checks.setup.assert_awaited_once()
    assert "Setup complete!" in result.output
    assert any(
        call.kwargs.get("allow_changes") for call in checks.diagnostic.call_args_list
    )


def test_doctor_fix_accessibility_is_only_attempted_with_fix(
    checks: SimpleNamespace,
) -> None:
    checks.normal["Accessibility"] = DiagnosticResult(
        "Accessibility", "fail", {"enabled": False}
    )
    assert CliRunner().invoke(cli, ["doctor", "serial"]).exit_code == 1
    checks.accessibility.assert_not_awaited()
    result = CliRunner().invoke(cli, ["doctor", "serial", "--fix", "--yes"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "enabled (auto-fixed)" in result.output
    checks.accessibility.assert_awaited_once_with("serial")


def test_doctor_menu_offers_diagnose_and_repair(
    checks: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checks.module, "is_interactive", lambda: True)
    seen: list[str] = []

    def choose(label: str, choices: list[SelectChoice]) -> None:
        seen.extend(choice.label for choice in choices)
        return None

    monkeypatch.setattr(checks.module, "select_prompt", choose)
    result = CliRunner().invoke(cli, ["doctor"])
    assert result.exit_code == 0
    assert seen == ["Diagnose", "Diagnose and repair"]
