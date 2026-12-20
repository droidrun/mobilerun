"""Exercise the local vault demo without a device or network."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from mobilerun_core.testing import FakeCredential

from tests.demos import vault_local_demo as demo
from tests.support.devices import FakeDriver, fake_device


def test_vault_local_demo_runs_offline(monkeypatch, capsys) -> None:
    events = []
    secret = "fake-password"
    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": "com.android.chrome"},
            "a11y_tree": [
                {
                    "className": "android.widget.EditText",
                    "resourceId": "com.android.chrome:id/url_bar",
                    "isEditable": True,
                    "isFocused": True,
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

    class TypedCredential(FakeCredential):
        async def _read_value(self, field, app):
            events.append(f"type {field}")
            return secret

    async def run():
        async with fake_device(driver=driver) as device:

            async def credentials(client):
                events.append("load")
                yield TypedCredential(
                    "com.android.chrome", "googleuberaccount", ["password"], id="id-1"
                )

            async def inventory(self):
                yield SimpleNamespace(
                    info=lambda: SimpleNamespace(id="local", state="device")
                )

            async def get(self, serial):
                return device

            @asynccontextmanager
            async def client():
                yield "sdk-client"

            monkeypatch.setattr(demo, "list_credentials", credentials)
            monkeypatch.setattr(demo, "cloud_client", client)
            monkeypatch.setattr(demo.LocalDevices, "list", inventory)
            monkeypatch.setattr(demo.LocalDevices, "get", get)
            await demo.main()

    asyncio.run(run())
    assert events == ["load", "type password"]
    assert ("input_text", (secret,)) in [(name, args) for name, args, _ in driver.calls]
    assert secret not in capsys.readouterr().out
    assert not any(name == "press_button" for name, _, _ in driver.calls)
