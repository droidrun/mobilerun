"""Exercise demo CLI paths without opening devices or spending credits."""

import subprocess
import sys

import pytest
from mobilerun_core import DeviceDisconnectedError

from tests.demos import vault_demo
from tests.support.paths import REPO_ROOT


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("app_demo", "counter"),
        ("intro_demo", "skills:"),
        ("local_tasks_demo", "completed: com.example.fake"),
        ("mailbox_demo", "Offline preview"),
        ("phone_demo", "Offline preview"),
        ("proxy_demo", "Offline preview"),
        ("task_demo", "Android version"),
        ("vault_demo", "demo-user"),
    ],
)
def test_demo_defaults_to_offline(name, output):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tests" / "demos" / f"{name}.py")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert output in result.stdout


def test_vault_reports_disconnected_device_in_one_line(monkeypatch, capsys):
    async def disconnected(*args, **kwargs):
        raise DeviceDisconnectedError("private target")

    monkeypatch.setattr(vault_demo, "main", disconnected)
    assert vault_demo.cli(["--live"]) == 1
    output = capsys.readouterr().err.splitlines()
    assert len(output) == 1
    assert "not reachable" in output[0]
    assert "private target" not in output[0]
