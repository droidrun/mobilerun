"""Exercise the easy macro demo without a phone."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from mobilerun.macro import load_macro
from tests.demos import easy_macro_demo
from tests.support.devices import FakeDriver, fake_device

_RECORDED = [
    ("start_app", ("com.android.settings",), {"activity": None}),
    ("swipe", (500, 1500, 500, 500), {"duration_ms": 300}),
]
_RESET = [
    ("stop_app", ("com.android.settings",), {}),
    ("press_button", ("home",), {}),
]


@pytest.fixture(autouse=True)
def _fast_and_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_MACRO_DELAY", "0")
    monkeypatch.setattr(easy_macro_demo, "PAUSE", 0)


def test_easy_macro_demo_records_resets_then_replays(tmp_path: Path) -> None:
    driver = FakeDriver()

    async def run() -> None:
        async with fake_device(driver=driver) as phone:
            await easy_macro_demo.main(phone)

    asyncio.run(run())

    assert driver.calls == _RECORDED + _RESET + _RECORDED
    steps = load_macro(tmp_path / "macros" / "easy-demo" / "v1.jsonl")
    assert [step.action.name for step in steps] == [
        "start_app",
        "wait",
        "swipe",
        "wait",
    ]
    times = [step.action.started_at for step in steps]
    assert None not in times and times == sorted(times)


def test_easy_macro_demo_runs_on_the_given_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver = FakeDriver()
    connect = AsyncMock()

    class Run:
        pass

    Run.connect = connect

    @asynccontextmanager
    async def open_client(**kwargs):
        async with fake_device(driver=driver) as phone:
            connect.return_value = phone
            yield Run()

    monkeypatch.setattr("mobilerun.cli.devices.base.device.open_client", open_client)
    monkeypatch.setattr("mobilerun_core.LocalDevices.get", Run.connect)
    monkeypatch.setattr("mobilerun_core.domains.CloudDevices.get", Run.connect)

    result = CliRunner().invoke(easy_macro_demo.cli, ["adb-1"])

    assert result.exit_code == 0, result.output
    assert connect.await_args.args == ("adb-1",)
    lines = result.output.splitlines()
    assert lines[0].startswith("1. Recorded 4 actions: ")
    assert lines[1:] == ["2. Reset the phone", "3. Replayed 4 actions"]
