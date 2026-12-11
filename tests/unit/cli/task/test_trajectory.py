import json
import socket
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk.types.task_get_trajectory_response import (
    TaskGetTrajectoryResponse,
    TrajectoryTrajectoryScreenshotEvent,
    TrajectoryTrajectoryScreenshotEventData,
)

from mobilerun.cli.app import cli
from mobilerun.clients.cloud.resources.tasks import Tasks
from mobilerun.errors.cloud import CloudResourceNotFound


def response(index=3, url="https://example.test/image"):
    event = TrajectoryTrajectoryScreenshotEvent.model_construct(
        event="ScreenshotEvent",
        data=TrajectoryTrajectoryScreenshotEventData.model_construct(
            index=index, url=url
        ),
    )
    return TaskGetTrajectoryResponse.model_construct(trajectory=[event])


def mock_transfer(monkeypatch, handler):
    original = httpx.AsyncClient
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_trajectory_json(monkeypatch):
    result = TaskGetTrajectoryResponse.model_validate({"trajectory": []})
    retrieve = AsyncMock(return_value=result)
    monkeypatch.setattr(Tasks, "trajectory", retrieve)
    result = CliRunner().invoke(cli, ["task", "trajectory", "task-1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"trajectory": []}
    retrieve.assert_awaited_once_with("task-1")


def test_trajectory_downloads_screenshots(monkeypatch, tmp_path):
    result = TaskGetTrajectoryResponse.model_validate(
        {
            "trajectory": [
                {
                    "event": "ScreenshotEvent",
                    "data": {"index": 3, "url": "https://example.test/image"},
                }
            ]
        }
    )
    monkeypatch.setattr(Tasks, "trajectory", AsyncMock(return_value=result))
    mock_transfer(monkeypatch, lambda request: httpx.Response(200, content=b"image"))
    result = CliRunner().invoke(
        cli, ["task", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "screenshot-3.png").read_bytes() == b"image"


@pytest.mark.parametrize("index", ["../x", True, "3"])
def test_trajectory_rejects_malformed_index(monkeypatch, tmp_path, index):
    monkeypatch.setattr(
        Tasks, "trajectory", AsyncMock(return_value=response(index=index))
    )
    result = CliRunner().invoke(
        cli, ["task", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert "Error:" in result.output
    assert not list(tmp_path.glob("screenshot-*.png"))


@pytest.mark.parametrize(
    "location",
    ["http://example.test/image", "https://localhost/image", "https://127.0.0.1/image"],
)
def test_trajectory_rejects_unsafe_redirect(monkeypatch, tmp_path, location):
    calls = []
    monkeypatch.setattr(Tasks, "trajectory", AsyncMock(return_value=response()))

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(302, headers={"Location": location})

    mock_transfer(monkeypatch, handler)
    result = CliRunner().invoke(
        cli, ["task", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert "Error:" in result.output
    assert len(calls) == 1


def test_trajectory_does_not_overwrite(monkeypatch, tmp_path):
    (tmp_path / "screenshot-3.png").write_bytes(b"original")
    monkeypatch.setattr(Tasks, "trajectory", AsyncMock(return_value=response()))
    mock_transfer(monkeypatch, lambda request: httpx.Response(200, content=b"new"))
    result = CliRunner().invoke(
        cli, ["task", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert "Error:" in result.output
    assert (tmp_path / "screenshot-3.png").read_bytes() == b"original"


def test_trajectory_does_not_follow_output_symlink(monkeypatch, tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"original")
    (tmp_path / "screenshot-3.png").symlink_to(target)
    monkeypatch.setattr(Tasks, "trajectory", AsyncMock(return_value=response()))
    mock_transfer(monkeypatch, lambda request: httpx.Response(200, content=b"new"))
    result = CliRunner().invoke(
        cli, ["task", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert target.read_bytes() == b"original"


def test_trajectory_rejects_private_dns_answer(monkeypatch, tmp_path):
    monkeypatch.setattr(Tasks, "trajectory", AsyncMock(return_value=response()))
    mock_transfer(
        monkeypatch, lambda request: pytest.fail("private address was requested")
    )
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 443))
        ],
    )
    result = CliRunner().invoke(
        cli, ["task", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert "Error:" in result.output


@pytest.mark.parametrize("address", ["fec0::1", "::ffff:127.0.0.1"])
def test_trajectory_rejects_unsafe_ipv6_answers(monkeypatch, tmp_path, address):
    monkeypatch.setattr(Tasks, "trajectory", AsyncMock(return_value=response()))
    mock_transfer(
        monkeypatch, lambda request: pytest.fail("unsafe address was requested")
    )
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, 443, 0, 0))
        ],
    )
    result = CliRunner().invoke(
        cli, ["task", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert "Error:" in result.output


def test_trajectory_not_found(monkeypatch):
    monkeypatch.setattr(
        Tasks, "trajectory", AsyncMock(side_effect=CloudResourceNotFound(status=404))
    )
    result = CliRunner().invoke(cli, ["task", "trajectory", "missing"])
    assert result.exit_code != 0
    assert "Task not found: missing" in result.output
