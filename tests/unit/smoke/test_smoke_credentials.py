"""Opt-in device credential, replay preflight, and cloud vault smoke tests."""

import asyncio
import json
import time
import traceback
from uuid import uuid4

import pytest
from mobilerun_core import AsyncDevice, AsyncMobilerun

from mobilerun.core.runs import ActionRecording
from mobilerun.macro import MacroStep, build_macro
from mobilerun.macro.errors import MacroError
from mobilerun.macro.player import MacroPlayer
from tests.support.macro import read_run_steps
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


@pytest.mark.smoke_device
def test_record_secret_and_replay_wait(local_ready, tmp_path, caplog, monkeypatch):
    from mobilerun.core.credentials import DictCredentials
    from mobilerun.macro.operator import MacroOperator
    from mobilerun.utils.credentials.masking import CredentialMasks

    caplog.set_level("DEBUG")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))

    async def run():
        async with AsyncMobilerun(hitl_gate=approve_smoke_tap) as core:
            device = await core.connect(
                SERIAL,
                backend="local-android-adb",
                use_tcp=True,
                portal_mode="required",
            )
            async with device:
                vault = DictCredentials({"TEST": VALUE}, device=device)
                try:
                    await settings_search(device)
                    recorder = ActionRecording(device, runs_dir=tmp_path)
                    async with recorder:
                        with CredentialMasks.scope(redactor=recorder.redactor):
                            async with recorder.extension_call(
                                "vault.type_secret", {"name": "TEST"}
                            ):
                                await vault.type_secret("TEST")
                        await device.wait(0.4)
                        recorder.finish("succeeded")
                    assert [row.action for row in read_run_steps(recorder.run_dir)] == [
                        "extension_call",
                        "wait",
                    ]
                    steps = recorder.run_dir / "steps.jsonl"
                    assert VALUE not in steps.read_text()
                    assert VALUE not in build_macro(steps, "credential").read_text()
                    path = build_macro(steps, "wait", step_ids={2})
                    started = time.monotonic()
                    result = await MacroOperator(path, delay_between_actions=0).do(
                        device, ""
                    )
                    assert result.success and time.monotonic() - started >= 0.4
                finally:
                    await vault.close()
                    await device.key("home")

    asyncio.run(run())
    assert VALUE not in caplog.text


@pytest.mark.smoke_cloud
def test_cloud_wait(cloud_ready):
    from mobilerun.clients.local.login_store import LoginStore
    from mobilerun.config.settings import get_settings

    async def run():
        async with AsyncMobilerun(
            bearer=LoginStore.from_settings().resolve_api_key(),
            base_url=get_settings().MOBILERUN_CLOUD_BASE_URL,
        ) as core:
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
        provider = CloudCredentials()
        try:
            items = await provider.list()
            if not items:
                pytest.skip("Cloud vault is empty")
            assert all(
                item["name"]
                and (item["package"] is None or isinstance(item["package"], str))
                for item in items
            )
        finally:
            await provider.close()

    asyncio.run(run())


@pytest.mark.smoke_device
def test_protected_step_prevents_navigation(local_ready, tmp_path):
    from mobilerun.core.credentials import CredentialPolicy, DictCredentials

    async def run():
        async with AsyncMobilerun() as core:
            async with await core.connect(
                SERIAL, backend="local-android-adb"
            ) as device:
                await assert_preflight(device)

    async def assert_preflight(device: AsyncDevice) -> None:
        vault = DictCredentials({"example": VALUE}, device=device)
        vault.policies = (CredentialPolicy("example", requires_approval=True),)
        try:
            macro = [
                MacroStep(
                    schema_version=2, i=1, action="key", args={"name_or_code": "home"}
                ),
                MacroStep(
                    schema_version=2,
                    i=2,
                    action="extension_call",
                    args={
                        "name": "vault.type_secret",
                        "arguments": {"name": "example"},
                    },
                ),
            ]
            async with ActionRecording(device, runs_dir=tmp_path) as recorder:
                with pytest.raises(MacroError, match="approval"):
                    await MacroPlayer(device, extensions=[vault]).replay_macro(macro)
                assert not (recorder.run_dir / "steps.jsonl").exists()
        finally:
            await vault.close()

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_missing_vault_field_preserves_http_status(request):
    request.getfixturevalue("real_env")
    from mobilerun.core.credentials import CloudCredentials
    from mobilerun.errors import CloudResourceNotFound

    async def run():
        vault = CloudCredentials(billing="no_commerce")
        value = uuid4().hex
        try:
            with pytest.raises(CloudResourceNotFound) as caught:
                await vault.update(
                    "ai.mobilerun.smoke.test", uuid4().hex, "password", value
                )
            assert caught.value.status == 404 and caught.value.value_safe
            assert value not in "".join(traceback.format_exception(caught.value))
        finally:
            await vault.close()

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_cloud_vault_write_and_cleanup(request, record_property):
    request.getfixturevalue("real_env")
    from mobilerun.core.credentials import CloudCredentials

    async def run():
        vault = CloudCredentials()
        package = "ai.mobilerun.smoke.test"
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
