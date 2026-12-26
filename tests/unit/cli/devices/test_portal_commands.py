"""CLI mappings to core's public local device API; no real devices."""

import importlib
from typing import Literal
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import LocalSetup, PortalStatus, SetupResult

from mobilerun.cli.app import cli
from mobilerun.cli.devices.utils import approval


@pytest.mark.parametrize(
    "args,expected,transport",
    [
        (["serial"], (("serial",), {"tcp": False}), "content"),
        (["serial", "--tcp"], (("serial",), {"tcp": True}), "tcp"),
        (
            ["http://localhost:8080"],
            ((), {"url": "http://localhost:8080", "token": "test-token"}),
            "http",
        ),
    ],
)
def test_ping_uses_requested_transport(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    expected: tuple[tuple[str, ...], dict[str, str | bool]],
    transport: Literal["content", "tcp", "http"],
) -> None:
    monkeypatch.setenv("MOBILERUN_DEVICE_TOKEN", "test-token")
    probe = AsyncMock(return_value=PortalStatus(transport, True))
    monkeypatch.setattr(LocalSetup, "ping_portal", probe)
    result = CliRunner().invoke(cli, ["device", "ping", *args])
    assert result.exit_code == 0, result.output
    probe.assert_awaited_once_with(*expected[0], **expected[1])
    assert "test-token" not in result.output


def test_ping_not_reachable_exits_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        LocalSetup,
        "ping_portal",
        AsyncMock(return_value=PortalStatus("content", False)),
    )
    result = CliRunner().invoke(cli, ["device", "ping", "serial"])
    assert result.exit_code == 1
    assert "Portal is not reachable" in result.output


@pytest.mark.parametrize("interactive", [False, True])
def test_setup_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    interactive: bool,
) -> None:
    setup = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(setup, "adb_missing", lambda: False)
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)
    prompts: list[str] = []

    async def confirm(message: str, *, default: bool) -> bool:
        prompts.append(message)
        return False

    monkeypatch.setattr(approval, "confirm_prompt_async", confirm)
    write = AsyncMock(return_value=SetupResult(True, "serial", "setup_portal"))
    monkeypatch.setattr(LocalSetup, "setup_portal", write)

    result = CliRunner().invoke(cli, ["device", "setup", "serial", "-pv", "0.7.1"])
    assert result.exit_code == 1, (result.output, result.exception)
    assert ("not approved" if interactive else "pass --yes") in result.output
    write.assert_not_awaited()
    assert len(prompts) == int(interactive)
    result = CliRunner().invoke(
        cli, ["device", "setup", "serial", "-pv", "0.7.1", "--yes"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Setup complete!" in result.output
    assert write.await_args.kwargs["portal_version"] == "0.7.1"
    assert len(prompts) == int(interactive)


def test_setup_manual_accessibility_is_not_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(setup, "adb_missing", lambda: False)
    monkeypatch.setattr(
        LocalSetup,
        "setup_portal",
        AsyncMock(
            return_value=SetupResult(
                False,
                "serial",
                "setup_portal",
                {
                    "package": "com.mobilerun.portal",
                    "install_completed": True,
                    "manual_needed": True,
                },
            )
        ),
    )
    result = CliRunner().invoke(cli, ["device", "setup", "serial", "--yes"])
    assert result.exit_code == 1, result.output
    assert "manually enable" in result.output
    assert "Setup complete!" not in result.output
