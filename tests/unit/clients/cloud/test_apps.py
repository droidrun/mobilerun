"""Cloud app library and APK upload contracts."""

import asyncio
import logging
import traceback
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from mobilerun_core import AppIdentity, AsyncMobilerun, UploadedApp, cloud_error_facts
from mobilerun_core.errors import AppOperationError, CloudRequestError

from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.core.workspace import Workspace
from mobilerun.errors import BillingRequired, CloudConnectionError
from mobilerun.models.billing import Billing


@pytest.mark.parametrize("billing", ["no_commerce", "included"])
def test_workspace_app_upload_refuses_before_sdk_or_core(monkeypatch, billing):
    monkeypatch.setenv("MOBILERUN_BILLING", billing)
    connect = Mock(side_effect=AssertionError("unexpected SDK client"))
    upload = AsyncMock()
    monkeypatch.setattr(cloud_connection, "cloud_client", connect)
    monkeypatch.setattr(AsyncMobilerun, "upload_app", upload)
    with pytest.raises(BillingRequired, match="requires billing='paid'") as caught:
        asyncio.run(Workspace().upload_app("unread.apk"))
    assert caught.value.given.value == billing
    assert not connect.called
    upload.assert_not_awaited()


def test_workspace_delegates_app_upload_and_normalizes_empty_version(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MOBILERUN_BILLING", "paid")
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
            Billing.PAID,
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
            ).upload_app(apk, billing="paid")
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
    monkeypatch.setattr(AsyncMobilerun, "upload_app", upload)
    workspace = Workspace(client=AsyncMock(), billing="paid")

    with pytest.raises(
        CloudConnectionError, match="^Prepare cloud app upload failed"
    ) as raised:
        asyncio.run(workspace.upload_app("sample.apk"))
    assert "private endpoint" not in str(raised.value)
