"""Cloud app library and APK upload contracts."""

import asyncio
import logging
import traceback
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_core import AppIdentity, AsyncMobilerun, UploadedApp, cloud_error_facts
from mobilerun_core.errors import AppOperationError, CloudRequestError

from mobilerun.clients.cloud import client as cloud_connection
from mobilerun.clients.local import apk as local_apk
from mobilerun.core.workspace import Workspace
from mobilerun.errors import CloudConnectionError
from mobilerun.models.billing import Billing


def test_workspace_delegates_app_upload_and_normalizes_empty_version(
    monkeypatch, tmp_path
):
    apk = tmp_path / "sample.apk"
    sdk = AsyncMock()
    upload = AsyncMock(
        return_value=UploadedApp("app-id", AppIdentity("org.example", 3, ""), "Example")
    )
    monkeypatch.setattr(AsyncMobilerun, "upload_app", upload)
    app = asyncio.run(Workspace(client=sdk).upload_app(apk))
    upload.assert_awaited_once_with(apk, client=sdk)
    assert app.identity == AppIdentity("org.example", 3)
    assert (app.resource_id, app.name, app.path) == ("app-id", "Example", apk)
    sdk.__aexit__.assert_not_awaited()


def test_upload_maps_core_failure_and_closes_owned_sdk(monkeypatch, tmp_path, caplog):
    apk = tmp_path / "sample.apk"
    client = AsyncMock()

    def connect(api_key, base_url, *, billing):
        assert (api_key, base_url, billing) == (
            "test",
            "https://account.test",
            Billing.INCLUDED,
        )
        return client

    monkeypatch.setattr(cloud_connection, "cloud_client", connect)
    url = "https://signed.test?token=upload-signature-canary"
    caplog.set_level(logging.INFO, logger="httpx")

    async def upload(_core, path, *, client):
        logging.getLogger("httpx").info("PUT %s", url)
        error = CloudRequestError(cloud_error_facts(httpx.ConnectError(url)))
        raise AppOperationError("APK upload request failed") from error

    monkeypatch.setattr(AsyncMobilerun, "upload_app", upload)
    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(
            Workspace(
                billing=Billing.INCLUDED,
                api_key="test",
                base_url="https://account.test",
            ).upload_app(apk)
        )
    error = raised.value
    for rendered in (
        str(error),
        repr(error),
        "".join(traceback.format_exception(error)),
    ):
        assert "signed.test" not in rendered
        assert "upload-signature-canary" not in rendered
    assert "upload-signature-canary" not in caplog.text
    client.__aexit__.assert_awaited_once()


def test_apk_metadata_from_build_tools(monkeypatch, tmp_path):

    monkeypatch.setattr(local_apk.shutil, "which", lambda name: "/sdk/aapt")
    monkeypatch.setattr(
        local_apk.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout="package: name='org.example' versionCode='12' versionName='1.2'\napplication-label:'Example'\n"
        ),
    )
    assert local_apk.inspect_apk(tmp_path / "app.apk") == (
        "org.example",
        12,
        "1.2",
        "Example",
    )
