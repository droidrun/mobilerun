"""The run wire format stores the route, not an observation handle ID."""

import json
from pathlib import Path

import pytest
from mobilerun_core import DriverDevice

from mobilerun.core.runs import ActionRecording
from tests.support.devices import FakeDriver


@pytest.mark.anyio
async def test_manifest_keeps_minimal_route_identity(tmp_path: Path) -> None:
    phone = DriverDevice.from_driver(FakeDriver(device_id="phone-route"))
    async with ActionRecording(phone, runs_dir=tmp_path) as recording:
        assert phone.observation_device_id != "phone-route"
        await phone.tap(1, 2)
    manifest = json.loads((recording.run_dir / "run.json").read_text())
    assert manifest["device"] == {"identifier": "phone-route", "platform": "android"}
