"""Offline diagnostics and repair fixture for doctor CLI tests."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import DiagnosticResult, LocalDevices, SetupResult
from mobilerun_core.local import LocalSetup

from mobilerun.models.diagnostics import CheckResult, Status


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    module = importlib.import_module("mobilerun.cli.doctor")
    monkeypatch.setattr(
        LocalDevices, "list_android_devices", AsyncMock(return_value=[])
    )
    ok = CheckResult("test", Status.PASS, "ready")
    monkeypatch.setattr(module, "check_sdk_version", AsyncMock(return_value=ok))
    monkeypatch.setattr(module, "check_config", AsyncMock(return_value=ok))
    normal = {
        r.check: r
        for r in (
            DiagnosticResult(
                "ADB",
                "pass",
                {"count": 1, "executable_path": "/opt/android/adb", "failure": None},
            ),
            DiagnosticResult("Device", "pass", {"state": "device"}),
            DiagnosticResult("Portal Installed", "pass", {"installed": True}),
            DiagnosticResult(
                "Portal Version",
                "pass",
                {"installed": "0.7.1", "compatible": "0.7.1", "mapping_fetched": True},
            ),
            DiagnosticResult("Accessibility", "pass", {"enabled": True}),
            DiagnosticResult("Content Provider", "pass"),
            DiagnosticResult("State (content)", "pass", {"missing_keys": ()}),
            DiagnosticResult("Screenshot (content)", "pass", {"bytes": 2048}),
            DiagnosticResult(
                "TCP Mode", "pass", {"forward_port": 17425, "failure": None}
            ),
            DiagnosticResult("State (tcp)", "pass", {"missing_keys": ()}),
            DiagnosticResult("Screenshot (tcp)", "pass", {"bytes": 2048}),
            DiagnosticResult("Keyboard", "pass", {"available": True}),
        )
    }

    async def diagnose(
        serial: str | None = None,
        *,
        client_version: str,
        checks: tuple[str, ...],
        allow_changes: bool = False,
    ) -> list[DiagnosticResult]:
        return [normal[check] for check in reversed(checks) if check in normal]

    diagnostic = AsyncMock(side_effect=diagnose)
    setup = AsyncMock(return_value=SetupResult(True, "serial", "setup_portal"))
    accessibility = AsyncMock(return_value=True)
    release = AsyncMock(side_effect=AssertionError("unexpected Portal release lookup"))
    monkeypatch.setattr(LocalSetup, "diagnose_android", diagnostic)
    monkeypatch.setattr(LocalSetup, "setup_portal", setup)
    monkeypatch.setattr(LocalSetup, "enable_portal_accessibility", accessibility)
    monkeypatch.setattr(LocalSetup, "latest_portal_release", release)
    return SimpleNamespace(
        module=module,
        normal=normal,
        diagnostic=diagnostic,
        setup=setup,
        accessibility=accessibility,
        release=release,
    )
