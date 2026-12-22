"""Local Android smoke checks for discovery, controls and diagnostics."""

import asyncio
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
from mobilerun_core import LocalSetup

from mobilerun import __version__
from mobilerun.config.migrations import CURRENT_VERSION
from tests.support.smoke_settings import SERIAL

pytestmark = pytest.mark.smoke_device


def _android_app_list(
    config: Path, *, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(Path(sys.executable).with_name("mobilerun")),
            "device",
            "app",
            "list",
            "--android",
            "--config",
            str(config),
        ],
        capture_output=True,
        text=True,
        timeout=90,
        env=env,
    )


def test_unavailable_android_serial_refuses_read_only_app_list(local_ready, tmp_path):
    """Even with an online phone, an unavailable serial cannot select it."""
    config = tmp_path / "device.yaml"
    config.write_text(f"_version: {CURRENT_VERSION}\ndevice: {{}}\n")
    serial = "nonexistent-mobilerun-smoke-serial"
    result = _android_app_list(config, env={**os.environ, "ANDROID_SERIAL": serial})
    assert result.returncode == 1 and f"ANDROID_SERIAL {serial}" in result.stderr


def test_grouped_app_list_discovers_only_android(single_local_android, tmp_path):
    config = tmp_path / "alternate.yaml"
    config.write_text(f"_version: {CURRENT_VERSION}\ndevice: {{}}\n")
    result = _android_app_list(config)
    assert result.returncode == 0, result.stderr
    assert f"Using {SERIAL}" in result.stderr
    assert result.stdout.strip()


def test_doctor_checks_existing_tcp_forward(local_ready):
    async def forward_port() -> int | None:
        results = await LocalSetup().diagnose_android(
            SERIAL, client_version=__version__, checks=("TCP Mode",)
        )
        for result in results:
            if result.check == "TCP Mode" and result.status == "pass":
                port = result.facts.get("forward_port")
                if isinstance(port, int):
                    return port
        return None

    before = asyncio.run(forward_port())
    if before is None:
        pytest.skip("requires an existing reachable Portal TCP forward")
    result = subprocess.run(
        [sys.executable, "-m", "mobilerun", "doctor", SERIAL],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert asyncio.run(forward_port()) == before
    assert result.returncode == 0, output
    assert "State (tcp)" in output and "Screenshot (tcp)" in output


def test_local_android_clipboard_reports_unsupported(local_ready):
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("mobilerun")),
            "device",
            "input",
            "clipboard",
            "get",
            SERIAL,
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 2
    assert "Clipboard commands require a cloud device ID." in result.stderr
