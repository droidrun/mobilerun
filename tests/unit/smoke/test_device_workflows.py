"""Opt-in device, CLI, Counter installation, and recording workflows."""

import asyncio
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
from mobilerun_core import AppIdentity, AsyncDevice, AsyncMobilerun

from mobilerun.core.runs import ActionRecording
from tests.support.macro import read_run_steps
from tests.support.smoke_settings import CLOUD_ID, SERIAL

PNG = b"\x89PNG\r\n\x1a\n"
COUNTER = "ai.droidrun.counter"


async def exercise(device: AsyncDevice) -> None:
    try:
        assert (await device.screenshot_bytes()).startswith(PNG)
        await device.start_app("com.android.settings")
        assert (await device.observe(screenshot=False)).elements
        assert await device.list_apps()
        await device.swipe(200, 800, 200, 400, ms=300)
        await device.tap(100, 100)
    finally:
        await device.key("home")


@pytest.mark.smoke_device
def test_local_device(local_ready):
    async def run() -> None:
        async with AsyncMobilerun() as core:
            async with await core.connect(
                SERIAL, backend="local-android-adb"
            ) as device:
                await exercise(device)

    asyncio.run(run())


@pytest.mark.smoke_device
def test_local_observation_and_recording(local_ready, tmp_path):
    async def run() -> None:
        async with AsyncMobilerun() as core:
            async with await core.connect(
                SERIAL, backend="local-android-adb"
            ) as device:
                try:
                    async with ActionRecording(device, runs_dir=tmp_path) as recording:
                        await device.start_app("com.android.settings")
                        assert (await device.observe(screenshot=False)).elements
                        await device.key("home")
                        recording.finish("succeeded")
                    row = read_run_steps(recording.run_dir)[-1]
                    assert row.ok and row.action == "key"
                    assert row.args == {"name_or_code": "home"}
                finally:
                    await device.key("home")

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_cloud_device(cloud_ready, cloud_run):
    async def run() -> None:
        async with cloud_run() as core:
            async with await core.connect(CLOUD_ID, backend="cloud") as device:
                await exercise(device)

    asyncio.run(run())


def cli(*args: str, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(Path(sys.executable).with_name("mobilerun")), *args],
        capture_output=True,
        text=True,
        timeout=90,
        env=env,
    )


@pytest.mark.smoke_device
def test_single_adb_device_default(single_local_android):
    env = os.environ.copy()
    # This case exercises local-only discovery, not mixed local/cloud selection.
    env.pop("MOBILERUN_API_KEY", None)
    result = cli("device", "app", "list", env=env)
    assert result.returncode == 0, result.stderr
    assert f"Using {SERIAL}" in result.stderr
    assert result.stdout.strip()


@pytest.mark.smoke_device
def test_config_default(local_ready, tmp_path):
    from mobilerun.config.migrations import CURRENT_VERSION

    config = tmp_path / "device.yaml"
    config.write_text(f"_version: {CURRENT_VERSION}\ndevice:\n  serial: {SERIAL}\n")
    result = cli("device", "app", "list", "--config", str(config), env=os.environ)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


@pytest.mark.smoke_cloud
def test_cloud_config_default(cloud_ready, tmp_path):
    from mobilerun.config.migrations import CURRENT_VERSION

    config = tmp_path / "device.yaml"
    config.write_text(f"_version: {CURRENT_VERSION}\ndevice:\n  serial: {CLOUD_ID}\n")
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    result = cli("device", "screen", "screenshot", "--config", str(config), env=env)
    assert result.returncode == 0, "Cloud screenshot failed; output withheld"
    image = Path(result.stdout.strip())
    assert image.is_relative_to(tmp_path)
    assert image.read_bytes().startswith(PNG)


@pytest.fixture
def counter_apk(real_smoke_apk: Path) -> Path:
    from mobilerun.clients.local.apk import inspect_apk

    if not real_smoke_apk.is_file():
        pytest.skip("Counter smoke APK missing; set MOBILERUN_SMOKE_APK")
    package, _, _, _ = inspect_apk(real_smoke_apk)
    if package != COUNTER:
        pytest.skip("Smoke APK is not the Counter app; refusing to modify another app")
    return real_smoke_apk


def _approve_app_changes(verb: str, args: Mapping[str, object]) -> bool:
    if verb == "device.install_app":
        source = args.get("source")
        return isinstance(source, Path) or (
            isinstance(source, AppIdentity) and source.app_id == COUNTER
        )
    return verb == "device.uninstall_app" and args.get("app_id") == COUNTER


async def _has_counter(device: AsyncDevice) -> bool:
    return any(app.identity.app_id == COUNTER for app in await device.list_apps())


async def _exercise_counter(device: AsyncDevice, source: Path | AppIdentity) -> None:
    if await _has_counter(device):
        pytest.skip(
            "Counter is already installed; refusing to replace a pre-existing app"
        )
    installed = False
    try:
        app = await device.install_app(source)
        installed = True
        assert app.package_name == COUNTER
        await device.start_app(app.package_name)
        assert await _has_counter(device)
    finally:
        if installed or await _has_counter(device):
            await device.uninstall_app(COUNTER)
    assert not await _has_counter(device)


@pytest.mark.smoke_device
def test_local_counter_install(local_ready, counter_apk):
    async def run() -> None:
        async with AsyncMobilerun(hitl_gate=_approve_app_changes) as core:
            async with await core.connect(
                SERIAL, backend="local-android-adb"
            ) as device:
                await _exercise_counter(device, counter_apk)

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_cloud_counter_install_and_uninstall(cloud_ready, cloud_run):
    # Use an existing library entry: APK uploads leave a shared server-side artifact.
    async def run() -> None:
        async with cloud_run(hitl_gate=_approve_app_changes) as core:
            async with await core.connect(CLOUD_ID, backend="cloud") as device:
                await _exercise_counter(device, AppIdentity(COUNTER))

    asyncio.run(run())


@pytest.mark.smoke_device
def test_record_named_home_then_replay_wait(local_ready, tmp_path, monkeypatch):
    from mobilerun.core.extensions import Extension, compile_tools, function
    from mobilerun.macro import MacroPlayer, build_macro, load_macro

    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))

    class Navigation(Extension):
        def __init__(self, device: AsyncDevice) -> None:
            super().__init__(name="navigation")
            self.device = device

        @function
        async def home(self) -> None:
            """Return the emulator to its home screen."""
            await self.device.key("home")

    async def run() -> None:
        async with AsyncMobilerun() as core:
            async with await core.connect(
                SERIAL, backend="local-android-adb"
            ) as device:
                navigation = Navigation(device)
                try:
                    (home_tool,) = compile_tools([navigation])
                    async with ActionRecording(device, runs_dir=tmp_path) as recording:
                        async with recording.extension_call(
                            home_tool.name, {}
                        ) as outcome:
                            outcome.set_result(await home_tool.invoke({}))
                        await device.wait(0.01)
                        recording.finish("succeeded")
                    home, wait = read_run_steps(recording.run_dir)
                    assert home.ok and home.action == "extension_call"
                    assert home.args == {"name": "navigation.home", "arguments": {}}
                    assert wait.ok and wait.action == "wait"
                    assert wait.args == {"seconds": 0.01}
                    path = build_macro(
                        recording.run_dir / "steps.jsonl", "home", step_ids={2}
                    )
                    assert await MacroPlayer(device).replay_macro(load_macro(path))
                finally:
                    await navigation.close()

    asyncio.run(run())
