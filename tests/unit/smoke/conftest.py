"""Isolated fixtures for explicitly requested real-service checks."""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Protocol

import pytest
from mobilerun_core import AsyncMobilerun, ConnectProxyRef, HitlGate
from mobilerun_sdk.resources.connect.proxies import AsyncProxiesResource
from mobilerun_sdk.resources.mailboxes.mailboxes import AsyncMailboxesResource
from mobilerun_sdk.resources.numbers.numbers import AsyncNumbersResource

from mobilerun.config.settings import get_settings
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.core.proxy import CloudFixedProxy
from mobilerun.errors import CloudResourceNotFound
from tests.support.smoke_settings import CLOUD_ID, PROVIDER, SERIAL


class CloudRunFactory(Protocol):
    def __call__(self, *, hitl_gate: HitlGate | None = None) -> AsyncMobilerun: ...


@pytest.fixture(autouse=True)
def android_sdk_for_smoke(monkeypatch, real_android_sdk, isolate_user_configuration):
    monkeypatch.setenv("ANDROID_HOME", real_android_sdk)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.is_relative_to(Path(__file__).parent):
            item.add_marker(pytest.mark.smoke)


@pytest.fixture
def cloud_run() -> CloudRunFactory:
    def open_run(*, hitl_gate: HitlGate | None = None) -> AsyncMobilerun:
        return AsyncMobilerun(
            base_url=get_settings().MOBILERUN_CLOUD_BASE_URL, hitl_gate=hitl_gate
        )

    return open_run


def cloud_key_present() -> bool:
    return bool(os.getenv("MOBILERUN_API_KEY"))


@pytest.fixture
def cloud_key(real_env) -> None:
    if not cloud_key_present():
        pytest.skip("MOBILERUN_API_KEY is not set")


@pytest.fixture
def created_resource(monkeypatch, record_property, cloud_key):
    """Capture new response IDs before checkout or readiness can fail."""
    created = []
    for cls, method, kind in (
        (AsyncMailboxesResource, "create", "mailbox"),
        (AsyncNumbersResource, "create", "number"),
        (AsyncProxiesResource, "buy", "proxy"),
    ):
        original = getattr(cls, method)

        async def capture(self, *args, _original=original, _kind=kind, **kwargs):
            response = await _original(self, *args, **kwargs)
            resource_id = (
                response.id
                if _kind == "proxy"
                else response.data.number_id if _kind == "number" else response.data.id
            )
            created.append((_kind, resource_id))
            record_property(f"created_{_kind}", resource_id)
            print(f"Created {_kind} ID: {resource_id}", file=sys.stderr, flush=True)
            return response

        monkeypatch.setattr(cls, method, capture)

    yield created

    async def cleanup():
        resources = {
            "mailbox": CloudMailbox,
            "number": CloudPhoneNumber,
            "proxy": CloudFixedProxy,
        }
        failures = []
        for kind, resource_id in reversed(created):
            try:
                async with asyncio.timeout(60):
                    await resources[kind](resource_id).release()
            except CloudResourceNotFound:
                pass
            except Exception as error:
                error.add_note(f"Smoke cleanup failed for {kind} {resource_id}.")
                failures.append(error)
                continue
            print(f"Released {kind} ID: {resource_id}", flush=True)
            record_property(f"released_{kind}", resource_id)
        if failures:
            raise ExceptionGroup("Smoke resource cleanup failed", failures)

    asyncio.run(cleanup())


@pytest.fixture
def cloud_connect_proxy(cloud_key) -> ConnectProxyRef:
    proxy_id = os.getenv("MOBILERUN_SMOKE_CONNECT_PROXY_ID")
    if not proxy_id:
        pytest.skip("MOBILERUN_SMOKE_CONNECT_PROXY_ID is not set")
    return ConnectProxyRef(proxy_id)


@pytest.fixture
def cloud_requirements(real_env, cloud_run: CloudRunFactory) -> dict[str, bool]:
    checks = {
        "Cloud API key present": cloud_key_present(),
        "Cloud API key accepted": False,
        "Cloud device exists": False,
        "Cloud device ready": False,
    }
    if not checks["Cloud API key present"]:
        return checks

    async def lookup() -> None:
        async with cloud_run() as run:
            async with asyncio.timeout(15):
                devices = await run.list_cloud_devices()
        checks["Cloud API key accepted"] = True
        device = next((item for item in devices if item.device_id == CLOUD_ID), None)
        checks["Cloud device exists"] = device is not None
        checks["Cloud device ready"] = device is not None and device.state == "ready"

    try:
        asyncio.run(lookup())
    except Exception:
        # Report facts only; exception chains can include transport details.
        pass
    return checks


@pytest.fixture
def local_android_ids() -> list[str]:
    async def lookup() -> list[str]:
        async with AsyncMobilerun() as run:
            async with asyncio.timeout(10):
                return [
                    device.device_id
                    for device in await run.list_devices(scope="local")
                    if device.info().backend == "local-android-adb"
                ]

    try:
        return asyncio.run(lookup())
    except Exception:
        return []


@pytest.fixture
def local_requirements(local_android_ids: list[str]) -> dict[str, bool]:
    return {"Local serial online": SERIAL in local_android_ids}


def _llm_credentials_present(auth_path: Path) -> bool:
    if not PROVIDER.endswith("_oauth"):
        return bool(os.getenv(PROVIDER.upper() + "_API_KEY"))
    try:
        profile = json.loads(auth_path.read_text())
    except (OSError, ValueError):
        return False
    slot = {
        "openai_oauth": "openaiOauth",
        "anthropic_oauth": "anthropicOauth",
        "gemini_oauth": "geminiOauth",
        "grok_oauth": "grokOauth",
    }.get(PROVIDER)
    return bool(isinstance(profile, dict) and slot and profile.get(slot))


@pytest.fixture
def requirements(cloud_requirements, local_requirements, copied_auth_profiles):
    return {
        **cloud_requirements,
        **local_requirements,
        "LLM credentials": _llm_credentials_present(copied_auth_profiles),
    }


@pytest.fixture
def cloud_ready(cloud_requirements):
    if not all(cloud_requirements.values()):
        pytest.skip("Cloud requirement missing; run test_00_requirements.py")


@pytest.fixture
def local_ready(local_requirements):
    if not local_requirements["Local serial online"]:
        pytest.skip("Local requirement missing; run test_00_requirements.py")


@pytest.fixture
def single_local_android(local_android_ids: list[str]) -> None:
    if local_android_ids != [SERIAL]:
        pytest.skip("requires exactly the configured local Android device")
