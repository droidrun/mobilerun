import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import AuthenticationError, NotFoundError
from mobilerun_sdk.types import TaskGetStatusResponse, TaskStopResponse

from mobilerun.cli.base import menu, safety
from mobilerun.clients.cloud.transport import client as connection
from mobilerun.errors.cloud import CloudAuthRequired
from mobilerun.models.billing import Billing


@pytest.fixture
def cli(monkeypatch):
    import mobilerun.cli.task as group

    monkeypatch.setattr(menu, "is_interactive", lambda: False)
    return group


@pytest.fixture
def remote(cli, monkeypatch):
    service = SimpleNamespace(
        get_status=AsyncMock(
            return_value=TaskGetStatusResponse(
                status="running", terminal=False, steps=3, message="Opening Settings"
            )
        ),
        stop=AsyncMock(return_value=TaskStopResponse(cancelled=True)),
    )
    opened = []

    @asynccontextmanager
    async def client(*args, billing):
        assert billing is Billing.NO_COMMERCE
        opened.append(True)
        yield SimpleNamespace(tasks=service)

    monkeypatch.setattr(connection, "cloud_client", client)
    return service, opened


def test_status_shows_available_results(cli, remote):
    result = CliRunner().invoke(cli.task, ["status", "abc"])
    assert result.exit_code == 0, result.output
    assert "running" in result.output
    assert "Opening Settings" in result.output
    remote[0].get_status.assert_awaited_once_with("abc")


def test_status_json_preserves_result_fields(cli, remote):
    remote[0].get_status.return_value = TaskGetStatusResponse(
        status="completed", terminal=True, steps=3, output={"ok": True}
    )
    result = CliRunner().invoke(cli.task, ["status", "abc", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "status": "completed",
        "terminal": True,
        "steps": 3,
        "output": {"ok": True},
    }


def test_status_prompts_for_missing_task_id(cli, remote, monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", lambda label: "prompted-id")
    result = CliRunner().invoke(cli.task, ["status"])
    assert result.exit_code == 0, result.output
    remote[0].get_status.assert_awaited_once_with("prompted-id")


@pytest.mark.parametrize(
    "error,code,message",
    [
        (NotFoundError, 404, "Task not found: abc"),
        (AuthenticationError, 401, "mobilerun account login"),
    ],
)
def test_status_cloud_errors_hide_server_details(cli, remote, error, code, message):
    secret = "sentinel-test-credential"
    response = httpx.Response(
        code, request=httpx.Request("GET", f"https://example.test/?token={secret}")
    )
    remote[0].get_status.side_effect = error(secret, response=response, body=secret)
    result = CliRunner().invoke(cli.task, ["status", "abc", "--json"])
    assert result.exit_code == 1
    assert message in result.stderr
    assert not result.stdout
    assert secret not in result.output


def test_status_requires_cloud_login(cli, monkeypatch):
    def missing(*args, billing):
        raise CloudAuthRequired(code="credentials_required")

    monkeypatch.setattr(connection, "cloud_client", missing)
    result = CliRunner().invoke(cli.task, ["status", "abc"])
    assert result.exit_code == 1
    assert "Not logged in" in result.stderr
    assert "mobilerun account login" in result.stderr


@pytest.mark.parametrize(
    "interactive,answer,yes,allowed,exit_code",
    [
        (True, True, False, True, 0),
        (True, False, False, False, 0),
        (True, False, True, True, 0),
        (False, False, True, True, 0),
        (False, False, False, False, 1),
    ],
)
def test_stop_requires_consent_before_opening_client(
    cli, remote, monkeypatch, interactive, answer, yes, allowed, exit_code
):
    service, opened = remote
    monkeypatch.setattr(menu, "is_interactive", lambda: interactive)
    prompt = AsyncMock(return_value=answer)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    args = ["stop", "abc"] + (["--yes"] if yes else [])
    result = CliRunner().invoke(cli.task, args)
    assert result.exit_code == exit_code, result.output
    assert prompt.await_count == int(interactive and not yes)
    if allowed:
        service.get_status.assert_awaited_once_with("abc")
        service.stop.assert_awaited_once_with("abc")
        assert "Stop requested for task abc" in result.output
    else:
        assert not opened
        service.get_status.assert_not_awaited()
        service.stop.assert_not_awaited()
    if exit_code:
        assert "pass --yes" in result.stderr


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled"])
def test_stop_skips_finished_tasks(cli, remote, state):
    service, _ = remote
    service.get_status.return_value = TaskGetStatusResponse(status=state, terminal=True)
    result = CliRunner().invoke(cli.task, ["stop", "abc", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "abc", "status": state}
    service.stop.assert_not_awaited()


def test_stop_json_sends_confirmation_to_stderr(cli, remote, monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", AsyncMock(return_value=True))
    result = CliRunner().invoke(cli.task, ["stop", "abc", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "abc", "cancelled": True}
    assert "This stops the task." in result.stderr


def test_stop_reports_rejected_cancellation(cli, remote):
    remote[0].stop.return_value = TaskStopResponse(cancelled=False)
    result = CliRunner().invoke(cli.task, ["stop", "abc", "--yes"])
    assert result.exit_code == 1
    assert "Task abc was not stopped" in result.stderr
