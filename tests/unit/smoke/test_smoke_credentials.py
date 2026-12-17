"""Opt-in device credential, replay preflight, and cloud vault smoke tests."""

import asyncio
import json
import time
import traceback
from uuid import uuid4

import pytest
from mobilerun_core import AsyncDevice, AsyncMobilerun

from mobilerun.core.credentials import CloudCredentials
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

    async def run():
        items = [item async for item in CloudCredentials.list()]
        if not items:
            pytest.skip("Cloud vault is empty")
        assert all(item["name"] and isinstance(item["package"], str) for item in items)

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_missing_vault_field_preserves_http_status(request):
    request.getfixturevalue("real_env")

    from mobilerun.errors import CloudResourceNotFound

    async def run():
        value = uuid4().hex
        with pytest.raises(CloudResourceNotFound) as caught:
            await CloudCredentials("ai.mobilerun.smoke.test").update(
                uuid4().hex, "password", value
            )
        assert caught.value.status == 404
        assert value not in "".join(traceback.format_exception(caught.value))

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_cloud_vault_write_and_cleanup(request, record_property):
    request.getfixturevalue("real_env")

    async def run():
        package = "ai.mobilerun.smoke.test"
        name = f"smoke-{uuid4().hex}"
        record_property("created_vault_credential", f"{package}/{name}")
        print(f"Vault credential for cleanup: {package}/{name}")
        try:
            vault = await CloudCredentials.create(
                package, name, {"password": "smoke-only-value"}
            )
            try:
                items = await vault.list_metadata()
            finally:
                await vault.close()
            assert any(
                item["name"] == name
                and item["package"] == package
                and set(item["fields"]) == {"password"}
                for item in items
            )
            metadata = await CloudCredentials.get(package, name)
            assert metadata == {
                "package": package,
                "name": name,
                "fields": ["password"],
            }
            vault = await CloudCredentials.create(
                package,
                name,
                {"password": "smoke-updated-value", "username": "smoke-user"},
            )
            await vault.close()
            await CloudCredentials(package).update(
                name, "password", "smoke-final-value"
            )
            items = [item async for item in CloudCredentials.list(package)]
            item = next(item for item in items if item["name"] == name)
            assert set(item["fields"]) == {"password", "username"}
            await CloudCredentials(package).delete(name, "username")
            items = [item async for item in CloudCredentials.list(package)]
            assert any(
                item["name"] == name and set(item["fields"]) == {"password"}
                for item in items
            )
        finally:
            await CloudCredentials(package).delete(name)
            items = [item async for item in CloudCredentials.list(package)]
            assert not any(item["name"] == name for item in items)
            record_property("deleted_vault_credential", f"{package}/{name}")
            print(f"Vault credential deleted and verified absent: {package}/{name}")

    asyncio.run(run())
