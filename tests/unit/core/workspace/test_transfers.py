"""Workspace, device, and SDK file transfers with offline transports."""

import asyncio
import logging
import subprocess
import sys
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_core import AppIdentity, FileOperationError
from mobilerun_sdk import AsyncMobilerun

from mobilerun import Workspace
from mobilerun.clients.cloud.billing import operations as operation_table
from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.errors import (
    BillingError,
    BillingRequired,
    CloudConnectionError,
    CloudPermissionDenied,
)
from mobilerun.models import App, Billing, WorkspaceFile
from tests.support.devices import FakeDriver, fake_device


def test_workspace_import_keeps_cloud_adapters_private_and_lazy() -> None:
    script = """
import sys
from mobilerun import Workspace

workspace_module = sys.modules[Workspace.__module__]
assert not hasattr(workspace_module, 'cloud_client')
assert not hasattr(workspace_module, 'cloud_apps')
assert not hasattr(workspace_module, 'cloud_files')
assert 'mobilerun_sdk' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_workspace_operations_borrow_the_same_sdk_without_closing_it() -> None:
    sdk = AsyncMock()
    sdk.files.list.return_value = SimpleNamespace(files=[])
    workspace = Workspace(client=sdk)
    assert asyncio.run(workspace.list_files()) == []
    asyncio.run(workspace.delete_file("file-id"))
    sdk.files.delete.assert_awaited_once_with("file-id")
    sdk.__aenter__.assert_not_awaited()
    sdk.__aexit__.assert_not_awaited()


def test_list_files_rejects_invalid_per_call_billing_before_sdk():
    list_files = AsyncMock()
    sdk = SimpleNamespace(files=SimpleNamespace(list=list_files))
    workspace = Workspace(client=sdk, billing="paid")
    with pytest.raises(BillingError):
        asyncio.run(workspace.list_files(billing="bogus"))
    list_files.assert_not_awaited()


def test_list_files_valid_per_call_billing_is_not_sdk_argument():
    list_files = AsyncMock(return_value=SimpleNamespace(files=[]))
    sdk = SimpleNamespace(files=SimpleNamespace(list=list_files))
    workspace = Workspace(client=sdk, billing="paid")
    assert asyncio.run(workspace.list_files(billing="no_commerce")) == []
    list_files.assert_awaited_once_with(zone="user")


def test_catalog_pagination_mapping_and_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    client = AsyncMock()
    client.__aenter__.return_value = client
    first = SimpleNamespace(
        bundle_id="one",
        display_name="One",
        id="a",
        version=SimpleNamespace(version_name="1", version_code=3),
    )
    second = SimpleNamespace(
        bundle_id="two",
        display_name="Two",
        id="b",
        version=SimpleNamespace(version_name=None, version_code=4),
    )
    client.apps.list.side_effect = [
        SimpleNamespace(items=[first], pagination=SimpleNamespace(has_next=True)),
        SimpleNamespace(items=[second], pagination=SimpleNamespace(has_next=False)),
    ]
    calls = []

    def connect(
        api_key: str | None, base_url: str | None, *, billing: Billing
    ) -> AsyncMock:
        calls.append((api_key, base_url, billing))
        return client

    monkeypatch.setattr(cloud_connection, "cloud_client", connect)
    workspace = Workspace(api_key="source", base_url="https://source.test")
    assert asyncio.run(workspace.list_apps()) == [
        App(AppIdentity("one", 3, "1"), "One", "a"),
        App(AppIdentity("two", 4), "Two", "b"),
    ]
    assert [call.kwargs["page"] for call in client.apps.list.await_args_list] == [1, 2]
    asyncio.run(workspace.delete_app("a"))
    client.apps.delete.assert_awaited_once_with("a")
    assert calls == [("source", "https://source.test", Billing.NO_COMMERCE)] * 2
    assert client.__aexit__.await_count == 2


def test_get_app_default_billing_and_client_cleanup_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOBILERUN_BILLING", "no_commerce")
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.apps.retrieve.return_value = SimpleNamespace(
        data=SimpleNamespace(bundle_id="one", display_name="One")
    )
    calls = []

    def connect(
        api_key: str | None, base_url: str | None, *, billing: Billing
    ) -> AsyncMock:
        calls.append((api_key, base_url, billing))
        return client

    monkeypatch.setattr(cloud_connection, "cloud_client", connect)
    app = asyncio.run(Workspace().get_app("a"))
    assert app.resource_id == "a"
    assert app.identity.app_id == "one"
    assert app.identity.version_code is None
    client.apps.retrieve.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        asyncio.run(Workspace().get_app("b"))
    assert calls == [(None, None, Billing.NO_COMMERCE)] * 2
    assert client.__aexit__.await_count == 2


def test_canonical_api_key_only_and_saved_login_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setattr(LoginStore, "load", lambda self: {"api_key": "saved"})
    monkeypatch.setenv("MOBILERUN_CLOUD_API_KEY", "obsolete")
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    assert LoginStore.from_settings().resolve_api_key() == "saved"
    monkeypatch.setenv("MOBILERUN_API_KEY", "canonical")
    assert LoginStore.from_settings().resolve_api_key() == "canonical"


def test_workspace_api_owns_client_and_downloads_into_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:

    now = datetime.now(timezone.utc)
    item = WorkspaceFile("id", "photo.jpg", "image/jpeg", 5, now)
    client = AsyncMock()
    client.__aenter__.return_value = client
    monkeypatch.setattr(
        cloud_connection, "cloud_client", lambda *args, **kwargs: client
    )
    client.files.list.return_value = SimpleNamespace(
        files=[
            SimpleNamespace(
                file_id="id",
                filename="photo.jpg",
                mime_type="image/jpeg",
                size_bytes=5,
                created_at=now,
            )
        ]
    )
    client.files.with_raw_response.download.return_value = SimpleNamespace(
        read=AsyncMock(return_value=b"image")
    )
    assert asyncio.run(Workspace().list_files()) == [item]
    result = asyncio.run(Workspace().download_file("id", tmp_path))
    assert result == tmp_path / "photo.jpg"
    assert result.read_bytes() == b"image"
    asyncio.run(Workspace().delete_file("id"))
    client.files.delete.assert_awaited_once_with("id")
    assert [call.kwargs for call in client.files.list.await_args_list] == [
        {"zone": "user"}
    ] * 2
    client.files.with_raw_response.download.assert_awaited_once_with("id")
    assert client.__aenter__.await_count == client.__aexit__.await_count == 3


def test_download_rejects_unknown_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:

    client = AsyncMock()
    client.__aenter__.return_value = client
    monkeypatch.setattr(
        cloud_connection, "cloud_client", lambda *args, **kwargs: client
    )
    client.files.list.return_value = SimpleNamespace(files=[])
    with pytest.raises(FileNotFoundError):
        asyncio.run(Workspace().download_file("missing", tmp_path))


@pytest.fixture
def workspace_client(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    client = AsyncMock()
    client.__aenter__.return_value = client
    monkeypatch.setattr(
        cloud_connection, "cloud_client", lambda *args, **kwargs: client
    )
    return client


def test_download_listing_error_uses_list_files_label(monkeypatch, workspace_client):
    key = "Workspace.list_files"
    operations = dict(operation_table.OPERATIONS)
    operations[key] = replace(operations[key], label="Find workspace files fixture")
    monkeypatch.setattr(operation_table, "OPERATIONS", operations)
    workspace_client.files.list.side_effect = httpx.ConnectError("offline")

    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(Workspace(billing="no_commerce").download_file("id"))
    assert raised.value.operation == "Find workspace files fixture"


@pytest.mark.parametrize("billing", ["no_commerce", "included"])
@pytest.mark.parametrize("pull", [False, True])
def test_workspace_upload_refuses_before_device_or_sdk(
    workspace_client, monkeypatch, billing, pull
):
    monkeypatch.setenv("MOBILERUN_BILLING", billing)
    driver = FakeDriver(supported={"pull_file"})
    workspace = Workspace()
    with pytest.raises(BillingRequired, match="requires billing='paid'") as caught:
        if pull:
            asyncio.run(workspace.pull_file(fake_device(driver=driver), "/source.bin"))
        else:
            asyncio.run(workspace.upload_file("unread.bin"))
    assert caught.value.given.value == billing
    assert driver.calls == []
    workspace_client.__aenter__.assert_not_awaited()


def test_workspace_file_round_trip(
    workspace_client: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOBILERUN_BILLING", "paid")
    now = datetime.now(timezone.utc)
    item = WorkspaceFile("source", "source.png", "image/png", 3, now)
    workspace_client.files.with_raw_response.download.return_value = SimpleNamespace(
        read=AsyncMock(return_value=b"\x00\xff!"),
    )
    driver = FakeDriver(supported={"push_file", "pull_file"})
    device = fake_device(driver=driver)
    staged = []

    async def upload(self: Workspace, path: Path, *, billing: Billing) -> WorkspaceFile:
        assert billing is Billing.PAID
        staged.append(path)
        assert path.name == "renamed.png"
        assert path.read_bytes() == b"\x00\xff!"
        return WorkspaceFile("uploaded", path.name, "image/png", 3, now)

    monkeypatch.setattr(Workspace, "upload_file", upload)

    async def run() -> WorkspaceFile:
        await Workspace().push_file(item, device, "/sdcard/renamed.png")
        return await Workspace(api_key="target", billing="no_commerce").pull_file(
            device, "/sdcard/renamed.png", billing="paid"
        )

    assert asyncio.run(run()) == WorkspaceFile(
        "uploaded", "renamed.png", "image/png", 3, now
    )
    assert driver.files == {"/sdcard/renamed.png": b"\x00\xff!"}
    assert len(staged) == 1 and not staged[0].exists()
    workspace_client.files.with_raw_response.download.assert_awaited_once_with("source")


def test_workspace_push_forwards_scan_media_only_when_requested(
    workspace_client: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = WorkspaceFile(
        "source", "photo.jpg", "image/jpeg", 5, datetime.now(timezone.utc)
    )
    workspace_client.files.with_raw_response.download.return_value = SimpleNamespace(
        read=AsyncMock(return_value=b"image"),
    )
    device = fake_device()
    push_file = AsyncMock()
    monkeypatch.setattr(device, "push_file", push_file)

    asyncio.run(Workspace().push_file(item, device, "/sdcard/photo.jpg"))
    push_file.assert_awaited_once_with(b"image", "/sdcard/photo.jpg")

    asyncio.run(
        Workspace().push_file(item, device, "/sdcard/photo.jpg", scan_media=True)
    )
    assert push_file.await_args_list[-1].args == (b"image", "/sdcard/photo.jpg")
    assert push_file.await_args_list[-1].kwargs == {"scan_media": True}


def test_pull_preserves_typed_core_error(workspace_client: AsyncMock) -> None:
    error = FileOperationError("file request failed")
    device = fake_device(driver=FakeDriver(failures={"pull_file": error}))
    with pytest.raises(FileOperationError) as caught:
        asyncio.run(Workspace().pull_file(device, "/sdcard/source.png", billing="paid"))
    assert caught.value is error
    workspace_client.__aenter__.assert_not_awaited()


def test_pull_billing_precedes_path_validation(
    workspace_client: AsyncMock,
) -> None:
    driver = FakeDriver(supported={"pull_file"})
    with pytest.raises(BillingRequired, match="requires billing='paid'"):
        asyncio.run(
            Workspace().pull_file(fake_device(driver=driver), "/", billing="included")
        )
    assert driver.calls == []
    workspace_client.__aenter__.assert_not_awaited()


@pytest.mark.parametrize("device_path", ["/", "..", "/sdcard/", "/sdcard/."])
def test_pull_requires_a_filename(device_path: str) -> None:
    driver = FakeDriver()
    with pytest.raises(ValueError, match="including its filename"):
        asyncio.run(
            Workspace().pull_file(
                fake_device(driver=driver), device_path, billing="paid"
            )
        )
    assert driver.calls == []


def test_upload_confirms_only_after_put_and_cancels_on_failure(
    workspace_client: AsyncMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MOBILERUN_BILLING", "paid")

    path = tmp_path / "photo.jpg"
    path.write_bytes(b"image")
    now = datetime.now(timezone.utc)
    resource = SimpleNamespace(
        upload_url=AsyncMock(
            return_value=SimpleNamespace(file_id="f1", put_url="https://put")
        ),
        confirm=AsyncMock(
            return_value=SimpleNamespace(
                file_id="f1",
                filename=path.name,
                mime_type="image/jpeg",
                size_bytes=5,
                created_at=now,
            )
        ),
        cancel_pending=AsyncMock(),
    )
    workspace_client.files = resource
    http = AsyncMock()
    http.__aenter__.return_value = http
    http.put.return_value = SimpleNamespace(raise_for_status=lambda: None)
    monkeypatch.setattr(httpx, "AsyncClient", lambda: http)
    result = asyncio.run(Workspace().upload_file(path))
    assert (result.id, result.name, result.size_bytes) == ("f1", "photo.jpg", 5)
    resource.upload_url.assert_awaited_once_with(
        filename="photo.jpg", mime_type="image/jpeg", size_bytes=5, zone="user"
    )
    http.put.assert_awaited_once_with(
        "https://put",
        content=b"image",
        headers={"Content-Type": "image/jpeg"},
        timeout=None,
    )
    resource.confirm.assert_awaited_once_with("f1")
    resource.cancel_pending.assert_not_awaited()
    http.put.side_effect = httpx.ConnectError("storage offline")
    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(Workspace().upload_file(path, billing="paid"))
    assert raised.value.operation == "Upload file"
    resource.cancel_pending.assert_awaited_once_with("f1")
    resource.confirm.assert_awaited_once_with("f1")


def test_upload_preparation_error_uses_table_label(workspace_client, tmp_path):
    path = tmp_path / "photo.jpg"
    path.write_bytes(b"image")
    workspace_client.files.upload_url.side_effect = httpx.ConnectError("offline")

    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(Workspace(billing="paid").upload_file(path))
    assert raised.value.operation == "Prepare file upload"


@pytest.mark.parametrize("status", [200, 403])
def test_sdk_download_redirect_hides_signature_and_strips_auth(
    caplog: pytest.LogCaptureFixture, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:

    requests = []
    signature = "storage-redirect-canary"
    caplog.set_level(logging.INFO, logger="httpx")
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "api.example":
            return httpx.Response(
                302,
                headers={"Location": f"https://storage.example/signed?sig={signature}"},
            )
        return httpx.Response(
            status, content=b"\x00\xff" if status == 200 else b"denied"
        )

    async def run() -> bytes:
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(respond), follow_redirects=True
        )
        client = AsyncMobilerun(
            api_key="test", base_url="https://api.example", http_client=http
        )
        monkeypatch.setattr(cloud_connection, "cloud_client", lambda *a, **kw: client)
        driver = FakeDriver(supported={"push_file"})
        item = WorkspaceFile(
            "id", "x", "application/octet-stream", 2, datetime.now(timezone.utc)
        )
        await Workspace().push_file(item, fake_device(driver=driver), "/x")
        return driver.files["/x"]

    if status == 200:
        assert asyncio.run(run()) == b"\x00\xff"
    else:
        with pytest.raises(CloudPermissionDenied) as caught:
            asyncio.run(run())
        assert signature not in "".join(traceback.format_exception(caught.value))
    assert len(requests) == 2
    assert "authorization" not in requests[1].headers
    assert requests[1].url.params["sig"] == signature
    assert signature not in caplog.text
