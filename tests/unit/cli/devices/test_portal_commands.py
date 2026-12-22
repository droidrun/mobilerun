"""CLI mappings to core's public local device API; no real devices."""

import importlib
from types import TracebackType
from typing import Literal
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun_core import PortalStatus, SetupResult
from mobilerun_core.local import LocalSetup

from mobilerun.cli.app import cli
from mobilerun.cli.utils import approval
from mobilerun.clients.cloud.transport import client as cloud_transport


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
def test_setup_gate(
    monkeypatch: pytest.MonkeyPatch,
    interactive: bool,
) -> None:
    setup = importlib.import_module("mobilerun.cli.devices.setup")
    monkeypatch.setattr(setup, "adb_missing", lambda: False)
    selection = importlib.import_module("mobilerun.cli.devices.base.selection")
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)
    prompts: list[str] = []

    async def confirm(message: str, *, default: bool) -> bool:
        prompts.append(message)
        return False

    monkeypatch.setattr(approval, "confirm_prompt_async", confirm)
    writes: list[str | None] = []

    class Core:
        def __init__(self, **kwargs: object) -> None:
            self.local = self
            self.local_setup = self

        async def __aenter__(self) -> "Core":
            return self

        async def __aexit__(
            self, *args: type[BaseException] | BaseException | TracebackType | None
        ) -> None:
            pass

        async def setup_portal(
            self,
            serial: str,
            *,
            client_version: str,
            apk_path: str | None,
            portal_version: str | None,
            latest: bool,
        ) -> SetupResult:
            writes.append(portal_version)
            return SetupResult(
                True,
                serial,
                "setup_portal",
                {"install_completed": True, "accessibility": True},
            )

    monkeypatch.setattr(selection, "AsyncMobilerun", Core)

    monkeypatch.setattr(cloud_transport, "CoreMobilerun", Core)
    result = CliRunner().invoke(cli, ["device", "setup", "serial", "-pv", "0.7.1"])
    assert result.exit_code == 1, (result.output, result.exception)
    assert ("not approved" if interactive else "pass --yes") in result.output
    assert writes == []
    assert len(prompts) == int(interactive)
    result = CliRunner().invoke(
        cli, ["device", "setup", "serial", "-pv", "0.7.1", "--yes"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Setup complete!" in result.output
    assert writes == ["0.7.1"]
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
