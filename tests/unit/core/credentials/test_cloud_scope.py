"""Package-scoped vault reads ignore foreign rows."""

from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import AsyncMobilerun, NotFoundError, PermissionDeniedError

from mobilerun.cli.base.vault_store import VaultStore
from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.core.credentials import CloudCredentials


@pytest.mark.anyio
async def test_account_package_list_does_not_relabel_foreign_rows():
    package_read = AsyncMock(
        return_value=NS(
            data=[
                NS(package_name="app-one", credential_name="mine", fields=[]),
                NS(package_name="app-two", credential_name="foreign", fields=[]),
            ]
        )
    )
    client = NS(credentials=NS(packages=NS(list=package_read)))
    vault = Vault(client=client)
    assert [entry.credential_name for entry in await vault.list_package("app.one")] == [
        "mine"
    ]
    store = VaultStore()
    store._vault._sdk = client
    assert await store.list("app.one") == [
        {"package": "app.one", "name": "mine", "fields": []},
    ]
    package_read.assert_awaited_with("app.one", extra_query={"values": "false"})


@pytest.mark.anyio
@pytest.mark.parametrize("save", [False, True])
async def test_missing_vault_package(monkeypatch, save):
    requests = []

    def respond(request):
        requests.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(404, json={"message": "Package missing"})
        return httpx.Response(
            200,
            json={
                "data": {
                    "packageName": "example.app",
                    "credentialName": "login",
                    "fields": [],
                },
                "success": True,
                "message": "ok",
            },
        )

    async with AsyncMobilerun(
        api_key="fixture",
        base_url="https://sdk-fixture.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as sdk:
        monkeypatch.setattr(
            "mobilerun.core.credentials.legacy.cloud.cloud_client", lambda *_: sdk
        )
        vault = CloudCredentials()
        if save:
            await vault.save("example.app", "login", {"password": "fixture"})
        else:
            assert await vault.list("example.app") == []

    assert requests == [("GET", "/credentials/packages/example.app")] + (
        [
            ("POST", "/credentials/packages"),
            ("POST", "/credentials/packages/example.app"),
        ]
        if save
        else []
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "package,status,error",
    [(None, 404, NotFoundError), ("example.app", 403, PermissionDeniedError)],
)
async def test_other_vault_list_failures_propagate(monkeypatch, package, status, error):
    transport = httpx.MockTransport(lambda _: httpx.Response(status, json={}))
    async with AsyncMobilerun(
        api_key="fixture",
        base_url="https://sdk-fixture.invalid",
        http_client=httpx.AsyncClient(transport=transport),
    ) as sdk:
        monkeypatch.setattr(
            "mobilerun.core.credentials.legacy.cloud.cloud_client", lambda *_: sdk
        )
        vault = CloudCredentials()
        with pytest.raises(error):
            await vault._credential_metadata(package)


@pytest.mark.anyio
async def test_legacy_cloud_uses_metadata_then_one_protected_read(monkeypatch):
    from mobilerun.core.extensions import compile_tools
    from tests.support.devices import FakeDriver, fake_device

    calls = []
    identifier = "ae1f0a3b-8120-47a4-a019-85fb21de6994"

    def respond(request):
        calls.append((request.method, request.url.path, dict(request.url.params)))
        row = {
            "id": identifier,
            "packageName": "example.app",
            "credentialName": "login",
            "source": "onepassword",
            "fields": [{"fieldType": "password", "value": "synthetic-only"}],
        }
        if "app" in request.url.params:
            return httpx.Response(200, json={"data": row})
        if request.url.path.endswith("/credentials"):
            return httpx.Response(
                200,
                json={
                    "items": [row],
                    "pagination": {"page": 1, "pages": 1, "hasNext": False},
                },
            )
        return httpx.Response(200, json={"data": [row]})

    sdk = AsyncMobilerun(
        api_key="synthetic",
        base_url="https://example.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    monkeypatch.setattr(
        "mobilerun.core.credentials.legacy.cloud.cloud_client", lambda *_: sdk
    )
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        vault = CloudCredentials(device=phone)
        try:
            assert await vault.list("example.app") == [
                {
                    "package": "example.app",
                    "name": "login",
                    "fields": ["password"],
                    "source": "1password",
                }
            ]
            _, alias = compile_tools([vault])
            assert alias.name == "vault.type_secret_login"
            await alias.invoke({})
            inputs = await vault.cloud_task_inputs()
            assert [
                (ref.package, ref.name) for ref in inputs.credential_references
            ] == [("example.app", "login")]
            assert "synthetic-only" not in repr(inputs)
            assert vault.secrets() == ()
        finally:
            await vault.close()
    assert [query for _, _, query in calls] == [
        {"values": "false"},
        {"values": "false"},
        {"app": "example.app"},
        {"page": "1", "values": "false"},
    ]
    assert identifier in calls[2][1]
    assert calls[0][1] == calls[1][1]
    assert sum(call[0] == "input_text" for call in driver.calls) == 1
    assert sdk.is_closed()


@pytest.mark.anyio
async def test_cloud_save_merges_fields_and_deletes_without_reading_values(monkeypatch):
    requests = []
    row = {
        "id": "ae1f0a3b-8120-47a4-a019-85fb21de6994",
        "packageName": "example.app",
        "credentialName": "login",
        "fields": [{"fieldType": "password"}],
    }

    def respond(request):
        requests.append((request.method, dict(request.url.params)))
        data = [row] if request.method == "GET" else row
        return httpx.Response(
            200, json={"data": data, "success": True, "message": "ok"}
        )

    sdk = AsyncMobilerun(
        api_key="synthetic",
        base_url="https://example.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    monkeypatch.setattr(
        "mobilerun.core.credentials.legacy.cloud.cloud_client", lambda *_: sdk
    )
    vault = CloudCredentials()
    try:
        await vault.save(
            "example.app", "login", {"password": "fixture", "email": "example"}
        )
        await vault.update("example.app", "login", "email", "changed")
        await vault.delete("example.app", "login", "email")
        await vault.delete("example.app", "login")
        assert vault.secrets() == ()
    finally:
        await vault.close()
    assert requests == [
        ("GET", {"values": "false"}),
        ("PATCH", {}),
        ("POST", {}),
        ("PATCH", {}),
        ("DELETE", {}),
        ("DELETE", {}),
    ]
