"""Opt-in device credential, replay preflight, and cloud vault smoke tests."""

import asyncio
import json
import time
import traceback
from uuid import uuid4

import pytest
from mobilerun_core import AsyncDevice, AsyncMobilerun

from tests.support.smoke_settings import CLOUD_ID, SERIAL

VALUE = "demo-user"


async def settings_search(device: AsyncDevice) -> None:
    await device.key("back")
    await device.start_app("com.android.settings")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = await device.observe()
        field = next(
            (
                element
                for element in state.elements or ()
                if (element.class_name or "").endswith("EditText")
            ),
            None,
        )
        if field:
            await device.tap_element(field)
            await device.wait(0.5)
            return
        search = next(
            (
                element
                for element in state.elements or ()
                if (element.resource_id or "").endswith("search_action_bar")
            ),
            None,
        )
        if search:
            await device.tap_element(search)
        await device.wait(0.5)
    raise AssertionError(
        "Settings search input did not become available within 15 seconds"
    )


async def approve_smoke_tap(action: str, _arguments: dict[str, object]) -> bool:
    return action == "device.tap_element"


@pytest.mark.smoke_device
@pytest.mark.parametrize("kind", ["dict", "file", "env"])
def test_credentials_type_real_field(local_ready, tmp_path, monkeypatch, caplog, kind):
    from mobilerun.core.credentials import (
        DictCredentials,
        EnvCredentials,
        FileCredentials,
    )

    caplog.set_level("DEBUG")

    async def run():
        async with AsyncMobilerun(hitl_gate=approve_smoke_tap) as core:
            device = await core.connect(
                SERIAL,
                backend="local-android-adb",
                use_tcp=True,
                portal_mode="required",
            )
            async with device:
                if kind == "dict":
                    provider = DictCredentials({"TEST": VALUE}, device=device)
                elif kind == "file":
                    path = tmp_path / "credentials.json"
                    path.write_text(json.dumps({"TEST": VALUE}))
                    path.chmod(0o600)
                    provider = FileCredentials(path, device=device)
                else:
                    monkeypatch.setenv("MOBILERUN_SECRET_TEST", VALUE)
                    provider = EnvCredentials(device=device)
                try:
                    await settings_search(device)
                    await provider.type_secret("TEST")
                    state = await device.observe()
                    assert any(
                        VALUE in (element.text or "")
                        for element in state.elements or ()
                    )
                finally:
                    await provider.close()
                    await device.key("home")

    asyncio.run(run())
    assert VALUE not in caplog.text


@pytest.mark.smoke_cloud
def test_cloud_wait(cloud_ready):
    from mobilerun.clients.cloud.transport.client import core_session

    async def run():
        async with core_session() as core:
            async with await core.connect(CLOUD_ID, backend="cloud") as device:
                try:
                    started = time.monotonic()
                    await device.wait(0.25)
                    assert time.monotonic() - started >= 0.25
                finally:
                    await device.key("home")

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_cloud_credentials_list(cloud_ready):
    from mobilerun.core.credentials import CloudCredentials

    async def run():
        provider = CloudCredentials("ai.mobilerun.smoke.test")
        try:
            items = await provider.list()
            if not items:
                pytest.skip("Cloud vault package is empty")
            assert all(
                item["name"]
                and (item["package"] is None or isinstance(item["package"], str))
                for item in items
            )
        finally:
            await provider.close()

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_missing_vault_field_preserves_http_status(request):
    request.getfixturevalue("real_env")
    from mobilerun.core.credentials import CloudCredentials
    from mobilerun.errors import CloudResourceNotFound

    async def run():
        vault = CloudCredentials("ai.mobilerun.smoke.test")
        value = uuid4().hex
        try:
            with pytest.raises(CloudResourceNotFound) as caught:
                await vault.update(
                    "ai.mobilerun.smoke.test", uuid4().hex, "password", value
                )
            assert caught.value.status == 404
            assert value not in "".join(traceback.format_exception(caught.value))
        finally:
            await vault.close()

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_cloud_vault_write_and_cleanup(request, record_property):
    request.getfixturevalue("real_env")
    from mobilerun.core.credentials import CloudCredentials

    async def run():
        package = "ai.mobilerun.smoke.test"
        vault = CloudCredentials(package)
        name = f"smoke-{uuid4().hex}"
        record_property("created_vault_credential", f"{package}/{name}")
        try:
            await vault.save(package, name, {"password": "smoke-only-value"})
            items = await vault.list(package)
            assert any(
                item["name"] == name
                and item["package"] == package
                and set(item["fields"]) == {"password"}
                for item in items
            )
            assert any(item["name"] == name for item in await vault.list())
            await vault.save(
                package,
                name,
                {"password": "smoke-updated-value", "username": "smoke-user"},
            )
            await vault.update(package, name, "password", "smoke-final-value")
            item = next(
                item for item in await vault.list(package) if item["name"] == name
            )
            assert set(item["fields"]) == {"password", "username"}
            await vault.delete(package, name, "username")
            assert any(
                item["name"] == name and set(item["fields"]) == {"password"}
                for item in await vault.list(package)
            )
        finally:
            try:
                await vault.delete(package, name)
                assert not any(
                    item["name"] == name for item in await vault.list(package)
                )
                record_property("deleted_vault_credential", f"{package}/{name}")
            finally:
                await vault.close()

    asyncio.run(run())
