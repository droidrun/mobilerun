"""Exercise the credential demo without a device or network."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud.transport import client as cloud_client
from mobilerun.errors import CloudAuthRequired
from tests.demos import credential_input_demo as demo
from tests.support.devices import FakeDriver, fake_device


def test_credential_input_demo_runs_offline(capsys, caplog) -> None:
    asyncio.run(demo.run_offline())
    output = capsys.readouterr()
    assert "Replayed 2 macro steps" in output.out
    assert demo.PASSWORD not in output.out + output.err
    assert demo.PASSWORD not in caplog.text


@pytest.mark.parametrize("requested", [None, "stopped"])
def test_live_rejects_missing_running_device(monkeypatch, requested) -> None:
    run = SimpleNamespace(
        list_cloud_devices=AsyncMock(
            return_value=[SimpleNamespace(id="stopped", state="stopped")]
        ),
        connect=AsyncMock(),
    )
    options = {}

    class Run:
        def __init__(self, **kwargs):
            options.update(kwargs)

        async def __aenter__(self):
            return run

        async def __aexit__(self, *args):
            pass

    from tests.support.devices import inventory_rows

    monkeypatch.setattr(cloud_client, "_GuardedCloudClient", Run)
    monkeypatch.setattr(
        demo.CloudDevices, "list", inventory_rows(run.list_cloud_devices)
    )
    monkeypatch.setattr(demo.CloudDevices, "get", run.connect)
    monkeypatch.setattr(
        cloud_client,
        "LoginStore",
        SimpleNamespace(
            from_settings=lambda: SimpleNamespace(resolve_api_key=lambda: "test-token")
        ),
    )
    monkeypatch.setattr(demo, "DEVICE_ID", requested)
    with pytest.raises(Exception, match="mobilerun device cloud resume ID") as error:
        asyncio.run(demo.main())
    assert "stopped" in str(error.value)
    assert options["api_key"] == "test-token"
    run.connect.assert_not_awaited()


def test_missing_login_has_clear_guidance(monkeypatch) -> None:
    monkeypatch.setattr(
        cloud_client,
        "LoginStore",
        SimpleNamespace(
            from_settings=lambda: SimpleNamespace(resolve_api_key=lambda: None)
        ),
    )
    with pytest.raises(CloudAuthRequired, match="mobilerun account login"):
        asyncio.run(demo.main())


def test_missing_amazon_field_refuses_replay() -> None:
    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": "com.amazon.mShop.android.shopping"},
            "a11y_tree": [
                {
                    "className": "android.widget.EditText",
                    "resourceId": "another_field",
                    "isFocused": True,
                    "boundsInScreen": {
                        "left": 65,
                        "top": 291,
                        "right": 1013,
                        "bottom": 404,
                    },
                }
            ],
        }
    )

    async def run() -> None:
        async with fake_device(driver=driver) as device:
            with pytest.raises(RuntimeError, match="Amazon email field not found"):
                await demo.replay(device)

    asyncio.run(run())
    assert not any(name in {"tap", "input_text"} for name, _, _ in driver.calls)
