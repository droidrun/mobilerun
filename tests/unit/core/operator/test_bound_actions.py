"""Offline checks for explicit native grants, observation and borrowed evidence."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from mobilerun_core import DeviceInfo, StaleElement, UnsupportedOperation
from mobilerun_core.domains import DictCredentials
from mobilerun_core.testing import FakeDevice

from mobilerun.core.operator.bindings import (
    InvalidOperation,
    RunFacts,
    bind_actions,
    observation_callback,
)
from mobilerun.core.operator.recording import check_recorder, recording_session
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_scope
from tests.support.devices import FakeDriver, fake_device


@pytest.mark.anyio
async def test_run_facts_supports_device_reads_from_legacy_selectors(monkeypatch):
    async with FakeDevice.build() as phone:
        info = DeviceInfo(id="example", platform="ios", name="Test phone")
        monkeypatch.setattr(phone, "info", lambda: info)
        monkeypatch.setattr(phone.state_provider, "tree_supported", False)
        facts = RunFacts.from_device(phone)
        monkeypatch.setattr(phone, "info", lambda: DeviceInfo(id="changed"))

    assert facts.info() is info
    assert facts.info().platform == "ios"
    assert facts.state_provider.tree_supported is False


def test_binding_never_adds_related_or_destructive_actions():
    async def run():
        driver = FakeDriver()
        async with fake_device(driver=driver) as phone:
            assert not tuple(bind_actions(phone, (), wait_duration=0))
            (tap,) = bind_actions(phone, ("tap", "uninstall_app"), wait_duration=0)
            assert tap.name == "tap"
            assert not driver.calls
            await tap.invoke({"x": 1, "y": 2}, None)
            assert [name for name, *_ in driver.calls] == ["tap"]
            screen = await observation_callback(phone)(screenshot=False)
            assert screen.screenshot is None

    asyncio.run(run())


def test_borrowing_requires_an_active_recorder(tmp_path):
    async def run():
        async with fake_device() as phone:
            recorder = ActionRecording(phone, runs_dir=tmp_path)
            with pytest.raises(ValueError, match="active"):
                check_recorder(phone, recorder, ())
            async with recorder:
                check_recorder(phone, recorder, ())
            with pytest.raises(ValueError, match="active"):
                check_recorder(phone, recorder, ())

    asyncio.run(run())


@pytest.mark.anyio
async def test_deep_links_require_http_host_without_userinfo():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        (link,) = bind_actions(phone, ["open_deep_link"], wait_duration=0)
        for url in (
            "file:///outside",
            "javascript:invalid",
            "https:///missing",
            "https://user:pass@example.invalid",
            "https://user@example.invalid",
            "https://:pass@example.invalid",
        ):
            with pytest.raises(InvalidOperation) as error:
                await link.invoke({"deep_link": url}, None)
            assert url not in str(error.value)
        assert not driver.calls
        await link.invoke({"deep_link": "https://example.invalid"}, None)
        assert [name for name, *_ in driver.calls] == ["open_deep_link"]


@pytest.mark.anyio
async def test_cloud_swipe_requires_whole_milliseconds_at_least_ten(monkeypatch):
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        info = replace(phone.info(), backend="cloud")
        monkeypatch.setattr(phone, "info", lambda: info)
        (swipe,) = bind_actions(phone, ["swipe"], wait_duration=0)
        args = dict(x1=1, y1=2, x2=3, y2=4)
        for duration in (9.0, 10.5):
            with pytest.raises(InvalidOperation, match="whole number"):
                await swipe.invoke(dict(args, ms=duration), None)
        assert not driver.calls
        await swipe.invoke(dict(args, ms=10.0), None)
        assert driver.calls == [("swipe", (1, 2, 3, 4), {"duration_ms": 10})]


@pytest.mark.anyio
async def test_binding_errors_hide_driver_details():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        tap, indexed = bind_actions(phone, ["tap", "tap_element"], wait_duration=0)
        with pytest.raises(InvalidOperation, match="StaleElement: observe the screen"):
            await indexed.invoke({"index": 1}, None)
        assert not driver.calls
        for failure, message in (
            (
                StaleElement("fixture-marker"),
                "StaleElement: observe the screen and select again",
            ),
            (
                UnsupportedOperation(
                    verb="tap", backend="fake", reason="fixture-marker"
                ),
                "UnsupportedOperation: this device cannot perform the action",
            ),
        ):
            driver.failures["tap"] = failure
            with pytest.raises(InvalidOperation) as error:
                await tap.invoke({"x": 1, "y": 2}, None)
            assert str(error.value) == message


@pytest.mark.anyio
async def test_screen_recorder_requires_same_handle_and_credential(tmp_path):
    credential = await DictCredentials({"login": "fixture-marker"}).get("/login")
    async with fake_device() as phone, fake_device() as other:
        async with ScreenRecording(
            phone, runs_dir=tmp_path, resources=[credential]
        ) as active:
            check_recorder(phone, active, [credential])
            with pytest.raises(ValueError, match="same device"):
                check_recorder(other, active, [credential])
        async with ScreenRecording(phone, runs_dir=tmp_path) as uncovered:
            with pytest.raises(ValueError, match="credential resources"):
                check_recorder(phone, uncovered, [credential])


@pytest.mark.anyio
async def test_recording_session_borrows_without_closing_and_respects_veto(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with fake_device() as phone:
        async with recording_session(phone, None, config) as (active, owned):
            assert owned and isinstance(active, ActionRecording)
            async with recording_session(
                phone, True, config, recorder=active
            ) as borrowed:
                assert borrowed == (active, False)
            check_recorder(phone, active, ())
            with recording_scope(enabled=False):
                async with recording_session(
                    phone, True, config, recorder=active
                ) as disabled:
                    assert disabled == (None, False)
        with pytest.raises(ValueError, match="active"):
            check_recorder(phone, active, ())
