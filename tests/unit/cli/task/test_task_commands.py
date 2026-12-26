import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import AsyncMobilerun, AuthenticationError, NotFoundError
from mobilerun_sdk.types import TaskGetStatusResponse, TaskStopResponse

from mobilerun.cli.base import menu, safety
from mobilerun.clients.cloud.transport import client as connection
from mobilerun.errors.cloud import CloudAuthRequired
from tests.support.cloud import REQUEST_DEFAULTS


@pytest.fixture
def cli(monkeypatch):
    import mobilerun.cli.task as group

    monkeypatch.setattr(menu, "is_interactive", lambda: False)

    async def get(collection, id):
        phone = await collection._client.get(id)
        phone.aclose = AsyncMock()
        return phone

    monkeypatch.setattr(group.Devices, "get", get)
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
    async def client(*args):
        opened.append(True)
        yield SimpleNamespace(tasks=service)

    monkeypatch.setattr(connection, "cloud_client", client)
    return service, opened


def test_status_shows_available_results(cli, remote):
    result = CliRunner().invoke(cli.task, ["status", "abc"])
    assert result.exit_code == 0, result.output
    assert "running" in result.output
    assert "Opening Settings" in result.output
    remote[0].get_status.assert_awaited_once_with("abc", **REQUEST_DEFAULTS)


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
    remote[0].get_status.assert_awaited_once_with("prompted-id", **REQUEST_DEFAULTS)


def test_run_json_missing_instruction_prompt_does_not_write_stdout(cli, monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)

    def prompt(label):
        assert label == "Instruction"
        print("instruction prompt")
        return ""

    monkeypatch.setattr(menu, "text_prompt", prompt)
    result = CliRunner().invoke(cli.task, ["run", "--json"])
    assert result.stdout == ""
    assert "instruction prompt" in result.stderr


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
    def missing(*args):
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
        service.get_status.assert_awaited_once_with("abc", **REQUEST_DEFAULTS)
        service.stop.assert_awaited_once_with(
            "abc", idempotency_key=None, **REQUEST_DEFAULTS
        )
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


def test_stop_uses_api_terminal_flag(cli, remote):
    service, _ = remote
    service.get_status.return_value = TaskGetStatusResponse(
        status="running", terminal=True
    )
    result = CliRunner().invoke(cli.task, ["stop", "abc", "--yes"])
    assert result.exit_code == 0, result.output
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


def test_run_forwards_options_and_keeps_json_stdout_clean(cli, monkeypatch):
    calls = []

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            get=AsyncMock(return_value=SimpleNamespace(id="phone", device_id="phone"))
        )

    class Operator:
        def __init__(self, *, client, base_url, on_task_started, on_task_warning):
            self.started = on_task_started

        async def do(self, device, instruction, **kwargs):
            calls.append((device.device_id, instruction, kwargs))
            self.started("task-1")
            return SimpleNamespace(
                success=True,
                model_dump=lambda **kw: {"success": True, "answer": "done"},
            )

    monkeypatch.setattr(cli, "open_client", open_client)
    monkeypatch.setattr(cli, "CloudAgentOperator", Operator)
    result = CliRunner().invoke(
        cli.task,
        [
            "run",
            "--device",
            "phone",
            "go",
            "--model",
            "x",
            "--no-vision",
            "--reasoning",
            "--timeout",
            "15",
            "--max-steps",
            "3",
            "--yes",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls == [
        (
            "phone",
            "go",
            {
                "llm_model": "x",
                "vision": False,
                "reasoning": True,
                "execution_timeout": 15,
                "max_steps": 3,
            },
        )
    ]
    assert json.loads(result.stdout) == {"success": True, "answer": "done"}
    assert "task-1" in result.stderr


def test_run_omitted_options_and_picker(cli, monkeypatch):
    calls = []

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            get=AsyncMock(return_value=SimpleNamespace(id="picked", device_id="picked"))
        )

    class Operator:
        def __init__(self, **kwargs):
            pass

        async def do(self, device, instruction, **kwargs):
            calls.append((device.device_id, instruction, kwargs))
            return SimpleNamespace(success=True, answer="done")

    monkeypatch.setattr(cli, "open_client", open_client)
    monkeypatch.setattr(cli, "CloudAgentOperator", Operator)
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr(
        cli,
        "pick_device",
        AsyncMock(return_value=SimpleNamespace(id="picked", device_id="picked")),
    )
    result = CliRunner().invoke(cli.task, ["run", "open", "settings", "--yes"])
    assert result.exit_code == 0, result.output
    assert calls == [
        (
            "picked",
            "open settings",
            {
                "llm_model": None,
                "vision": None,
                "reasoning": None,
                "execution_timeout": None,
                "max_steps": None,
            },
        )
    ]


def test_run_reports_missing_device(monkeypatch):
    from mobilerun.cli.task import task

    transport = httpx.MockTransport(
        lambda _: httpx.Response(404, json={"message": "raw-body-canary"})
    )

    @asynccontextmanager
    async def open_client(**kwargs):
        async with AsyncMobilerun(
            api_key="fixture",
            base_url="https://sdk-fixture.invalid",
            http_client=httpx.AsyncClient(transport=transport),
        ) as sdk:
            yield sdk

    monkeypatch.setattr("mobilerun.cli.task.open_client", open_client)
    device_id = "11111111-1111-1111-1111-111111111111"
    result = CliRunner().invoke(task, ["run", "--device", device_id, "go", "--yes"])
    assert result.exit_code == 1
    assert result.stderr == f"Error: Device not found: {device_id}\n"


def test_run_requires_confirmation_noninteractively(cli, monkeypatch):
    monkeypatch.setattr(safety, "can_prompt", lambda stream: False)
    result = CliRunner().invoke(cli.task, ["run", "--device", "phone", "go"])
    assert result.exit_code != 0
    assert "pass --yes" in str(result.exception) or "pass --yes" in result.output


@pytest.mark.parametrize("as_json", [False, True])
def test_run_unsuccessful_task_exits_one_after_output(cli, monkeypatch, as_json):
    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(get=AsyncMock(return_value=SimpleNamespace()))

    class Operator:
        def __init__(self, **kwargs):
            pass

        async def do(self, *args, **kwargs):
            return SimpleNamespace(
                success=False,
                answer="failed task",
                model_dump=lambda **kw: {"success": False, "answer": "failed task"},
            )

    monkeypatch.setattr(cli, "open_client", open_client)
    monkeypatch.setattr(cli, "CloudAgentOperator", Operator)
    args = ["run", "--device", "phone", "go", "--yes"]
    if as_json:
        args.append("--json")
    result = CliRunner().invoke(cli.task, args)
    assert result.exit_code == 1
    assert "failed task" in result.stdout


def test_run_confirms_before_start(cli, monkeypatch):
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(safety, "can_prompt", lambda stream: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    result = CliRunner().invoke(cli.task, ["run", "--device", "phone", "go"])
    assert result.exit_code != 0
    prompt.assert_awaited_once_with(
        "Run cloud task on phone: go?\nAI usage uses included credits first, then prepaid credits and permitted paid overage.",
        default=True,
    )


def test_json_picker_uses_stderr_for_interactivity_and_prompt(cli, monkeypatch):
    import sys

    import click

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            get=AsyncMock(return_value=SimpleNamespace(id="picked", device_id="picked"))
        )

    async def picker(*args):
        click.echo("Pick a phone")
        return SimpleNamespace(id="picked", device_id="picked")

    class Operator:
        def __init__(self, **kwargs):
            pass

        async def do(self, *args, **kwargs):
            return SimpleNamespace(
                success=True, model_dump=lambda **kw: {"success": True}
            )

    monkeypatch.setattr(cli, "open_client", open_client)
    monkeypatch.setattr(cli, "CloudAgentOperator", Operator)
    monkeypatch.setattr(cli, "is_interactive", lambda: sys.stdout is sys.stderr)
    monkeypatch.setattr(cli, "pick_device", picker)
    result = CliRunner().invoke(cli.task, ["run", "go", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"success": True}
    assert "Pick a phone" in result.stderr


@pytest.mark.parametrize("stage", ["complete", "submit", "stop", "stop-error"])
def test_run_real_operator_with_fake_sdk(cli, monkeypatch, stage):
    import asyncio

    from mobilerun_core import DeviceInfo

    phone = SimpleNamespace(
        id="phone", device_id="phone", info=lambda: DeviceInfo("phone", "cloud")
    )

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(get=AsyncMock(return_value=phone), tasks=service)

    @asynccontextmanager
    async def attach(*args, **kwargs):
        if stage in {"stop", "stop-error"}:
            raise asyncio.CancelledError()
        yield SimpleNamespace(iter_lines=lambda: lines())

    async def lines():
        if False:
            yield ""

    service = SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(id="task-1")),
        get_status=AsyncMock(
            return_value=SimpleNamespace(
                status="completed",
                terminal=True,
                succeeded=True,
                message="done",
                output=None,
                steps=1,
            )
        ),
        stop=AsyncMock(return_value=SimpleNamespace(cancelled=False)),
        with_streaming_response=SimpleNamespace(attach=attach),
    )
    if stage == "submit":
        service.run.side_effect = asyncio.CancelledError()
    elif stage == "stop-error":
        service.stop.side_effect = RuntimeError("network")

    @asynccontextmanager
    async def client(*args):
        yield SimpleNamespace(tasks=service)

    monkeypatch.setattr(cli, "open_client", open_client)
    monkeypatch.setattr(connection, "cloud_client", client)
    result = CliRunner().invoke(
        cli.task, ["run", "--device", "phone", "go", "--yes", "--json"]
    )
    service.run.assert_awaited_once_with(device_id="phone", task="go")
    assert result.exit_code == (0 if stage == "complete" else 130), result.output
    if stage == "complete":
        assert json.loads(result.stdout)["success"] is True
    else:
        assert not result.stdout
        if stage == "submit":
            assert "may have started" in result.stderr and "dashboard" in result.stderr
        else:
            assert "mobilerun task stop task-1" in result.stderr


def test_task_list_table_and_json(cli, remote):
    from mobilerun_sdk.types.task_list_response import Item

    item = Item.model_validate(
        {
            "id": "task-1",
            "deviceId": "phone-1",
            "displayId": 1,
            "llmModel": "model",
            "ownerId": "owner",
            "status": "running",
            "terminal": False,
            "task": "Open settings",
            "tmpDevice": False,
            "userId": "user",
            "createdAt": "2026-01-01T00:00:00Z",
        }
    )
    remote[0].list = AsyncMock(
        return_value=SimpleNamespace(
            items=[item], pagination=SimpleNamespace(has_next=False)
        )
    )
    result = CliRunner().invoke(
        cli.task, ["list", "--status", "running", "--limit", "3"]
    )
    assert result.exit_code == 0, result.output
    for text in ("task-1", "phone-1", "running", "Open settings"):
        assert text in result.output
    remote[0].list.assert_awaited_once_with(page=1, page_size=3, status="running")
    result = CliRunner().invoke(cli.task, ["list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)[0]["id"] == "task-1"


def test_task_list_empty(cli, remote):
    remote[0].list = AsyncMock(
        return_value=SimpleNamespace(
            items=[], pagination=SimpleNamespace(has_next=False)
        )
    )
    result = CliRunner().invoke(cli.task, ["list"])
    assert result.exit_code == 0, result.output
    assert "No tasks" in result.output


@pytest.mark.parametrize("args", [["run"], []])
def test_run_prompts_for_instruction_once(cli, monkeypatch, args):
    from unittest.mock import Mock

    prompt = Mock(side_effect=["Open settings and turn on dark mode", ""])
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(cli, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", prompt)
    monkeypatch.setattr(menu, "select_prompt", lambda *a, **k: "run")
    monkeypatch.setattr(safety, "can_prompt", lambda _: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", AsyncMock(return_value=True))
    monkeypatch.setattr(
        cli,
        "pick_device",
        AsyncMock(return_value=SimpleNamespace(id="phone", device_id="phone")),
    )
    do = AsyncMock(return_value=SimpleNamespace(success=True, answer="done"))
    monkeypatch.setattr(
        cli, "CloudAgentOperator", lambda **kwargs: SimpleNamespace(do=do)
    )

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(get=AsyncMock(return_value=SimpleNamespace()))

    monkeypatch.setattr(cli, "open_client", open_client)
    result = CliRunner().invoke(cli.task, args)
    assert result.exit_code == 0, result.output
    prompt.assert_called_once_with("Instruction")
    assert do.await_args.args[1] == "Open settings and turn on dark mode"


def test_run_empty_instruction_cancels_once(cli, monkeypatch):
    from unittest.mock import Mock

    prompt = Mock(return_value="  ")
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", prompt)
    result = CliRunner().invoke(cli.task, ["run"])
    assert result.exit_code == 0
    assert "Cancelled." in result.stderr
    prompt.assert_called_once_with("Instruction")


def test_list_not_found_error_has_no_empty_task_id(cli, remote):
    response = httpx.Response(
        404, request=httpx.Request("GET", "https://example.test/tasks")
    )
    remote[0].list = AsyncMock(
        side_effect=NotFoundError("missing", response=response, body=None)
    )
    result = CliRunner().invoke(cli.task, ["list"])
    assert result.exit_code == 1
    assert "Tasks not found" in result.stderr
    assert "Task not found: " not in result.stderr
