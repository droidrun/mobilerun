"""Cloud app library and APK upload contracts."""

import asyncio
import logging
import traceback
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import mobilerun_core
import pytest
from mobilerun_core import AppIdentity, InstalledApp
from mobilerun_sdk import UploadError
from mobilerun_sdk.sdk import AsyncApp, AsyncAppManager

from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.core.workspace import Workspace
from mobilerun.errors import CloudConnectionError


@pytest.fixture(autouse=True)
def metadata(monkeypatch):
    monkeypatch.setattr(
        mobilerun_core,
        "inspect_apk",
        AsyncMock(
            return_value=InstalledApp(AppIdentity("org.example", 3, ""), "Example")
        ),
    )


def test_workspace_delegates_app_upload_and_normalizes_empty_version(
    monkeypatch, tmp_path
):
    apk = tmp_path / "sample.apk"
    sdk = AsyncMock()
    sdk.api_key = None
    upload = AsyncMock(
        return_value=AsyncApp(
            sdk, "app-id", SimpleNamespace(display_name="Example"), info_root=""
        )
    )
    monkeypatch.setattr(AsyncAppManager, "upload", upload)
    app = asyncio.run(Workspace(client=sdk).upload_app(apk))
    upload.assert_awaited_once_with(
        files=[apk],
        bundle_id="org.example",
        display_name="Example",
        version_code=3,
        version_name="",
        platform="android",
    )
    mobilerun_core.inspect_apk.assert_awaited_once_with(apk)
    assert app.identity == AppIdentity("org.example", 3)
    assert (app.resource_id, app.name, app.path) == ("app-id", "Example", apk)
    sdk.__aexit__.assert_not_awaited()


def test_owned_upload_does_not_resolve_credentials_twice(monkeypatch, tmp_path):
    client = AsyncMock()
    client.__aenter__.return_value = client
    monkeypatch.setattr(cloud_connection, "cloud_client", lambda *args: client)
    sdk = client
    upload = AsyncMock(
        return_value=AsyncApp(
            sdk, "app-id", SimpleNamespace(display_name="Example"), info_root=""
        )
    )
    monkeypatch.setattr(AsyncAppManager, "upload", upload)
    apk = tmp_path / "sample.apk"

    app = asyncio.run(Workspace().upload_app(apk))

    assert app.resource_id == "app-id"
    upload.assert_awaited_once_with(
        files=[apk],
        bundle_id="org.example",
        display_name="Example",
        version_code=3,
        version_name="",
        platform="android",
    )
    client.__aexit__.assert_awaited_once()


def test_upload_maps_core_failure_and_closes_owned_sdk(monkeypatch, tmp_path, caplog):
    apk = tmp_path / "sample.apk"
    client = AsyncMock()

    def connect(api_key, base_url):
        assert (api_key, base_url) == (
            "test",
            "https://account.test",
        )
        return client

    monkeypatch.setattr(cloud_connection, "cloud_client", connect)
    url = "https://signed.test?token=upload-signature-canary"
    caplog.set_level(logging.INFO, logger="httpx")

    async def upload(manager, **kwargs):
        logging.getLogger("httpx").info("PUT %s", url)
        raise UploadError() from httpx.ConnectError(url)

    monkeypatch.setattr(AsyncAppManager, "upload", upload)
    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(
            Workspace(
                api_key="test",
                base_url="https://account.test",
            ).upload_app(apk)
        )
    error = raised.value
    assert error.operation == "Upload cloud app"
    for rendered in (
        str(error),
        repr(error),
        "".join(traceback.format_exception(error)),
    ):
        assert "signed.test" not in rendered
        assert "upload-signature-canary" not in rendered
    assert "upload-signature-canary" not in caplog.text
    client.__aexit__.assert_awaited_once()


def test_upload_maps_raw_transport_failure_with_keyed_request(monkeypatch):
    upload = AsyncMock(side_effect=httpx.ConnectError("private endpoint"))
    monkeypatch.setattr(AsyncAppManager, "upload", upload)
    sdk = AsyncMock()
    sdk.api_key = "borrowed-key"
    workspace = Workspace(client=sdk)

    with pytest.raises(
        CloudConnectionError, match="^Prepare cloud app upload failed"
    ) as raised:
        asyncio.run(workspace.upload_app("sample.apk"))
    assert "private endpoint" not in str(raised.value)
