"""Opt-in device credential and cloud vault smoke tests."""

import asyncio
import json
import time
from uuid import uuid4

import pytest
from mobilerun_core import AsyncDevice, AsyncMobilerun

from mobilerun.clients.cloud.transport.client import core_session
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
        async with AsyncMobilerun() as core:
            device = await core.connect(
                SERIAL,
                backend="local-android-adb",
                use_tcp=True,
                portal_mode="required",
            )
            async with device:
                if kind == "dict":
                    provider = DictCredentials({"TEST": VALUE})
                elif kind == "file":
                    path = tmp_path / "credentials.json"
                    path.write_text(json.dumps({"TEST": VALUE}))
                    path.chmod(0o600)
                    provider = FileCredentials(path)
                else:
                    monkeypatch.setenv("MOBILERUN_SECRET_TEST", VALUE)
                    provider = EnvCredentials()
                try:
                    await settings_search(device)
                    await provider.type_secret(device, "TEST")
                    state = await device.observe()
                    assert any(
                        VALUE in (element.text or "")
                        for element in state.elements or ()
                    )
                finally:
                    await provider.aclose()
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
        async with core_session() as core:
            items = [item async for item in core.credentials.list()]
            if not items:
                pytest.skip("Cloud vault is empty")
            assert all(item.package_name and item.credential_names for item in items)

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_missing_vault_field_is_rejected(request):
    request.getfixturevalue("real_env")

    async def run():
        async with core_session() as core:
            vault = await core.credentials.connect("ai.mobilerun.smoke.test")
            with pytest.raises(LookupError):
                await vault.lookup(uuid4().hex, field="password")

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_cloud_vault_write_and_cleanup(request, record_property):
    request.getfixturevalue("real_env")

    async def run():
        package = "ai.mobilerun.smoke.test"
        name = f"smoke-{uuid4().hex}"
        record_property("created_vault_credential", f"{package}/{name}")
        print(f"Vault credential for cleanup: {package}/{name}")
        async with core_session() as core:
            try:
                vault = await core.credentials.create(
                    package_name=package,
                    credential_name=name,
                    fields=[{"field_type": "password", "value": "smoke-only-value"}],
                )
                assert name in vault.credential_names
                await vault.update(name, "password", "smoke-final-value")
                await vault.update(name, "username", "smoke-user")
                assert set(
                    next(e.fields for e in vault.entries if e.credential_name == name)
                ) == {
                    "password",
                    "username",
                }
                await vault.delete(name, "username")
                assert set(
                    next(e.fields for e in vault.entries if e.credential_name == name)
                ) == {"password"}
            finally:
                import sys

                original = sys.exception()
                try:
                    vault = await core.credentials.connect(package)
                    await vault.delete(name)
                    assert name not in vault.credential_names
                    record_property("deleted_vault_credential", f"{package}/{name}")
                except Exception as cleanup_error:
                    record_property("vault_cleanup_failed", f"{package}/{name}")
                    if original is not None:
                        raise BaseExceptionGroup(
                            "Vault test and cleanup failed", [original, cleanup_error]
                        ) from None
                    raise

    asyncio.run(run())
