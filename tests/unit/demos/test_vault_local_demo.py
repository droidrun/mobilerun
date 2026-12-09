"""Exercise the local vault demo without a device or network."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

from mobilerun.core.credentials import DictCredentials
from mobilerun.models.credentials import Credential
from mobilerun.models.recording import RECORDING_SCHEMA_VERSION
from tests.demos import vault_local_demo as demo
from tests.support.devices import FakeDriver, fake_device


def test_vault_local_demo_runs_offline(monkeypatch, capsys) -> None:
    events = []
    secret = "fake-password"
    entries = {
        ("com-ubercab", "googleuberaccount"): {
            "username": "fake-user",
            "password": secret,
        }
    }
    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": "com.android.chrome"},
            "a11y_tree": [
                {
                    "className": "android.widget.EditText",
                    "resourceId": "com.android.chrome:id/url_bar",
                    "isEditable": True,
                    "boundsInScreen": {
                        "left": 240,
                        "top": 160,
                        "right": 876,
                        "bottom": 310,
                    },
                }
            ],
        }
    )

    class Vault(DictCredentials):
        def __init__(self, *, device=None):
            super().__init__({}, device=device)

        async def save(self, package, name, fields):
            events.append("save")
            entries[(package, name)] = fields

        async def _list_credentials(self, package=None):
            return [
                Credential(p, n, fields)
                for (p, n), fields in entries.items()
                if package is None or package == p
            ]

        async def list(self, package=None):
            events.append("load")
            return await self._credential_metadata(package)

        async def type_secret(self, *args, **kwargs):
            await super().type_secret(*args, **kwargs)
            events.append("typed")

        async def delete(self, package, name):
            events.append("delete")
            del entries[(package, name)]

    async def run() -> None:
        async with fake_device(driver=driver) as device:

            async def list_android_devices():
                return [SimpleNamespace(device_id="local", state="device")]

            async def connect(serial, backend):
                return device

            @asynccontextmanager
            async def session(**kwargs):
                yield SimpleNamespace(
                    local=SimpleNamespace(list_android_devices=list_android_devices),
                    connect=connect,
                )

            monkeypatch.setattr(demo, "CloudCredentials", Vault)
            monkeypatch.setattr(demo, "core_session", session)
            await demo.main()

    asyncio.run(run())
    assert events[0] == "load"
    assert "typed" in events
    assert "save" not in events
    assert "delete" not in events
    assert ("input_text", (secret,)) in [(name, args) for name, args, _ in driver.calls]
    assert secret not in capsys.readouterr().out
    rows = [json.loads(line) for line in demo.MACRO_PATH.read_text().splitlines()]
    assert all(row["schema_version"] == RECORDING_SCHEMA_VERSION for row in rows)
    assert not any(name == "press_button" for name, _, _ in driver.calls)
