"""Existing cloud phone checks and explicitly opted-in billable lifecycle tests."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from mobilerun_core import ConnectProxyRef
from mobilerun_core.domains import CloudDevices, DictCredentials
from mobilerun_sdk import NotFoundError

from mobilerun.clients.cloud.resources.api_keys import ApiKeys
from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.errors.cloud import CloudAuthenticationError
from mobilerun.errors.operators import OperatorNotSupported
from tests.support.smoke_phone import open_smoke_phone
from tests.support.smoke_settings import CLOUD_ID

pytestmark = pytest.mark.smoke_cloud


def test_cloud_info_and_wait_ready(cloud_ready, cloud_run):
    async def exercise() -> None:
        async with cloud_run() as run:
            assert (await run.devices.retrieve(CLOUD_ID)).id == CLOUD_ID
            assert (await run.devices.wait_ready(CLOUD_ID, timeout=30)).state == "ready"

    asyncio.run(exercise())


def test_cloud_rejects_local_secrets(cloud_ready, cloud_run):
    async def exercise() -> None:
        async with cloud_run() as run, cloud_client() as sdk:
            async with await CloudDevices(client=run).get(CLOUD_ID) as device:
                vault = DictCredentials({"test": "not-a-real-secret"})
                operator = CloudAgentOperator(
                    client=sdk, extensions=[await vault.get("/test")]
                )
                with pytest.raises(OperatorNotSupported, match="non-cloud-native"):
                    await operator.do(device, "This must never be submitted")

    asyncio.run(exercise())


def test_paid_cloud_create_lifecycle(
    cloud_run, cloud_connect_proxy: ConnectProxyRef, record_property
):
    async def exercise() -> None:
        name = f"SDK lifecycle smoke {uuid4().hex}"
        record_property("device_name", name)
        async with cloud_run() as run:
            async with open_smoke_phone(
                run,
                name=name,
                proxy=cloud_connect_proxy,
            ) as device:
                record_property("created_device", device.id)
                handle = run.with_options(max_retries=0).devices
                info = await handle.retrieve(device.id)
                assert info.id == device.id
                assert info.type == "android_cloud_phone"
                assert info.billing_strategy == "minute"
                await handle.stop(device.id)
                await handle.resume(device.id)
                await handle.wait_ready(device.id)
                await handle.reboot(device.id)
                await handle.wait_ready(device.id)
                await handle.reset(device.id)
                await handle.wait_ready(device.id)

    asyncio.run(exercise())


def test_auto_create_and_terminate(
    cloud_run, cloud_connect_proxy: ConnectProxyRef, record_property
):
    async def exercise() -> None:
        name = f"SDK ownership smoke {uuid4().hex}"
        record_property("device_name", name)
        async with cloud_run() as run:
            async with open_smoke_phone(
                run,
                name=name,
                proxy=cloud_connect_proxy,
            ) as device:
                device_id = device.id
                record_property("created_device", device_id)
            # Check the close side effect with public control-plane metadata.
            assert all(
                item.state == "terminated"
                for item in [d.info() async for d in CloudDevices(client=run).list()]
                if item.id == device_id
            )
            record_property("terminated_device", device_id)

    asyncio.run(exercise())


def test_unknown_cloud_device_has_clear_error(cloud_key, cloud_run):
    async def exercise() -> None:
        async with cloud_run() as run:
            unknown = "00000000-0000-0000-0000-000000000000"
            with pytest.raises(NotFoundError) as failure:
                await run.devices.retrieve(unknown)
            assert failure.value.status_code == 404

    asyncio.run(exercise())


def test_status_json_excludes_connection_credentials(cloud_ready):
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("mobilerun")),
            "device",
            "cloud",
            "status",
            CLOUD_ID,
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode:
        pytest.fail("Cloud status command failed; output withheld")
    fields = json.loads(result.stdout).keys()
    assert {"id", "state"} <= fields
    assert not {"streamToken", "stream_token", "streamUrl", "stream_url"}.intersection(
        fields
    )


@pytest.mark.parametrize("args", [["device", "list", "--cloud"], ["account", "status"]])
def test_cloud_cli(cloud_ready, args):
    result = subprocess.run(
        [str(Path(sys.executable).with_name("mobilerun")), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (
        result.returncode == 0
    ), "Cloud CLI failed (output withheld to protect credentials)"
    if args[:2] == ["device", "list"]:
        assert CLOUD_ID in result.stdout


def test_missing_cloud_key(monkeypatch, cloud_run):
    for name in ("MOBILERUN_API_KEY", "MOBILERUN_CLOUD_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    async def exercise() -> None:
        from mobilerun.errors.cloud import CloudAuthRequired

        with pytest.raises(CloudAuthRequired):
            cloud_run()

    asyncio.run(exercise())


def test_cloud_ping_reports_unsupported(cloud_ready):
    result = subprocess.run(
        [str(Path(sys.executable).with_name("mobilerun")), "device", "ping", CLOUD_ID],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "supports Android targets only" in result.stderr


def test_real_api_key_is_valid(cloud_key):
    asyncio.run(ApiKeys(api_key=os.environ["MOBILERUN_API_KEY"]).validate())


def test_bad_api_key_is_invalid(real_env):
    with pytest.raises(CloudAuthenticationError):
        asyncio.run(
            ApiKeys(
                api_key="obviously-invalid-mobilerun-api-key",
            ).validate()
        )
