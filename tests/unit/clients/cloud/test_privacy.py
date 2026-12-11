"""Signed transfer diagnostics and cloud vault contracts."""

import asyncio
import logging
import traceback
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_core import Secret
from mobilerun_sdk import APIStatusError, AsyncMobilerun, BadRequestError, NotFoundError

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.core.credentials.cloud import CloudCredentials
from mobilerun.core.workspace import Workspace
from mobilerun.errors import (
    CloudAPIError,
    CloudPermissionDenied,
    CloudValidationError,
)
from tests.support.devices import FakeDriver, fake_device


def test_unguarded_sdk_emits_debug_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    sdk = AsyncMobilerun(
        api_key="default-key-canary",
        base_url="https://example.test",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        ),
    )

    async def run():
        try:
            await sdk.numbers.retrieve(
                "id", extra_headers={"Authorization": "Bearer control-canary"}
            )
        finally:
            await sdk.close()

    asyncio.run(run())
    assert "control-canary" in caplog.text


def test_resource_boundary_hides_explicit_authorization_in_sdk_debug_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    sdk = AsyncMobilerun(
        api_key="default-key-canary",
        base_url="https://example.test",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        ),
    )

    async def run():
        try:
            async with CloudResource(client=sdk)._request("test") as client:
                await client.numbers.retrieve(
                    "id", extra_headers={"Authorization": "Bearer explicit-canary"}
                )
        finally:
            await sdk.close()

    asyncio.run(run())
    assert "explicit-canary" not in caplog.text
    assert "default-key-canary" not in caplog.text


def test_borrowed_client_is_guarded_without_being_closed(caplog):
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    sdk = AsyncMobilerun(
        api_key="default-key-canary",
        base_url="https://example.test",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        ),
    )

    async def run():
        async with cloud_connection.use_cloud_client(sdk, None, None) as borrowed:
            await borrowed.devices.number.retrieve(
                "id", extra_headers={"Authorization": "Bearer borrowed-canary"}
            )
        assert not sdk.is_closed()
        await sdk.close()

    asyncio.run(run())
    assert "borrowed-canary" not in caplog.text
    assert "default-key-canary" not in caplog.text


@pytest.mark.parametrize("resource", ["webhooks", "numbers"])
def test_factory_client_hides_explicit_authorization_for_all_resources(
    monkeypatch, caplog, resource
):
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    original = httpx.AsyncClient.__init__
    seen = []

    def respond(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={})

    def init(client, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        original(client, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)

    async def run():
        async with cloud_connection.cloud_client(
            "default-key-canary", "https://example.test"
        ) as sdk:
            if resource == "webhooks":
                await sdk.webhooks.list(
                    extra_headers={"Authorization": "Bearer explicit-canary"}
                )
                await sdk.webhooks.list()
            else:
                await sdk.devices.number.retrieve(
                    "id", extra_headers={"Authorization": "Bearer explicit-canary"}
                )
                await sdk.devices.number.retrieve("id")

    asyncio.run(run())
    assert seen == ["Bearer explicit-canary", "Bearer default-key-canary"]
    assert "explicit-canary" not in caplog.text
    assert "default-key-canary" not in caplog.text


def test_number_retrieve_forwards_id():
    retrieve = AsyncMock(return_value=NS(data=NS()))
    sdk = NS(numbers=NS(retrieve=retrieve))

    async def run():
        await Numbers(client=sdk).retrieve("number-id")

    asyncio.run(run())
    retrieve.assert_awaited_once_with("number-id")


@pytest.mark.parametrize("operation", ["save", "create_field", "update"])
def test_sdk_request_options_never_log_secrets(caplog, operation):
    secret = "sdk-sentinel-password-987654"
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    sdk = AsyncMobilerun(
        api_key="test",
        base_url="https://example.test",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(400, json={"message": secret})
            )
        ),
    )

    async def run():
        vault = Vault(client=sdk)
        try:
            with pytest.raises(CloudValidationError) as err:
                if operation == "save":
                    await vault.save(
                        "pkg",
                        "name",
                        {"password": secret},
                    )
                elif operation == "create_field":
                    await vault.create_field(
                        "pkg",
                        "name",
                        "password",
                        secret,
                    )
                else:
                    await vault.update(
                        "pkg",
                        "name",
                        "password",
                        secret,
                    )
            assert err.value.status == 400
            assert secret not in "".join(traceback.format_exception(err.value))
        finally:
            await sdk.close()

    asyncio.run(run())
    assert not any("Request options" in r.getMessage() for r in caplog.records)
    assert all(secret not in repr(r.__dict__) for r in caplog.records)


@pytest.mark.parametrize("status", [200, 403])
def test_signed_file_upload_hides_query(status, monkeypatch, caplog, tmp_path):
    url = "https://storage.invalid/blob?sig=first-canary"
    seen = []

    def respond(request):
        seen.append(str(request.url))
        return httpx.Response(status, text="data")

    caplog.set_level(logging.INFO, logger="httpx")
    actual = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: actual(transport=httpx.MockTransport(respond), **kw),
    )
    sdk = AsyncMock()
    path = tmp_path / "file.apk"
    path.write_bytes(b"data")
    monkeypatch.setattr(
        cloud_connection, "cloud_client", lambda *a, **kw: nullcontext(sdk)
    )
    sdk.files.upload_url.return_value = NS(put_url=url, file_id="file")
    sdk.files.confirm.return_value = NS(
        file_id="file",
        filename=path.name,
        mime_type="application/octet-stream",
        size_bytes=4,
        created_at=None,
    )
    call = Workspace().upload_file(path)

    text = ""
    if status == 403:
        with pytest.raises(CloudAPIError) as err:
            asyncio.run(call)
        text = "".join(traceback.format_exception(err.value))
    else:
        asyncio.run(call)
    assert seen == [url]
    assert "first-canary" not in text
    assert all("first-canary" not in record.getMessage() for record in caplog.records)


def rejection(status, body):
    response = httpx.Response(
        status,
        headers={"x-request-id": "vault-req"},
        request=httpx.Request("POST", "https://vault.invalid"),
    )
    return APIStatusError(str(body), response=response, body=body)


@pytest.mark.parametrize(
    ("action", "label"),
    [
        ("save", "Save vault credential"),
        ("create_field", "Create vault field"),
        ("update", "Update vault field"),
    ],
)
def test_vault_write_preserves_label_without_sdk_echo(action, label):
    sdk = AsyncMock()
    credential = sdk.credentials.packages.credentials
    password = "vault-canary"
    method, args = {
        "save": (credential.create, ({"password": password},)),
        "create_field": (credential.fields.create, ("password", password)),
        "update": (credential.fields.update, ("password", password)),
    }[action]
    method.side_effect = rejection(403, {"echo": password})
    with pytest.raises(CloudPermissionDenied) as err:
        asyncio.run(getattr(Vault(client=sdk), action)("pkg", "name", *args))
    assert err.value.operation == label
    assert password not in str(err.value)
    assert password not in "".join(traceback.format_exception(err.value))
    assert err.value.__context__ is None and err.value.__cause__ is None


def test_resource_error_traceback_cannot_print_sdk_secret():
    canary = "account-server-trace-canary"
    sdk = NS(
        numbers=NS(retrieve=AsyncMock(side_effect=rejection(403, {"echo": canary})))
    )
    with pytest.raises(CloudPermissionDenied) as err:
        asyncio.run(Numbers(client=sdk).retrieve("id"))
    assert canary not in "".join(traceback.format_exception(err.value))
    assert err.value.__context__ is None and err.value.__cause__ is None


@pytest.mark.parametrize("action", ["save", "create_field", "update"])
def test_credentials_writes_preserve_typed_status(monkeypatch, action):
    sdk = AsyncMock()
    packages = sdk.credentials.packages
    packages.list.return_value = NS(
        data=(
            []
            if action == "save"
            else [NS(package_name="pkg", credential_name="name", fields=[])]
        )
    )
    method = {
        "save": packages.credentials.create,
        "create_field": packages.credentials.fields.create,
        "update": packages.credentials.fields.update,
    }[action]
    method.side_effect = rejection(403, {"echo": "vault-canary"})
    monkeypatch.setattr(
        "mobilerun.core.credentials.cloud.cloud_client", lambda *a, **kw: sdk
    )
    vault = CloudCredentials()
    with pytest.raises(CloudPermissionDenied) as err:
        if action == "update":
            asyncio.run(vault.update("pkg", "name", "password", "vault-canary"))
        else:
            asyncio.run(vault.save("pkg", "name", {"password": "vault-canary"}))
    assert (err.value.status, err.value.request_id) == (403, None)
    assert err.value.__context__ is None and err.value.__cause__ is None


def test_validation_with_null_location_is_still_a_cloud_error():
    exc = rejection(422, {"detail": [{"loc": None}]})
    assert type(CloudErrorMapper.from_exception(exc)) is CloudValidationError


class FakeVault:
    def __init__(self):
        self.data = {}
        self.credentials = self
        self.packages = self
        self.fields = Fields(self)

    async def list_all(self):
        return NS(data=[NS(package_name=p) for p in self.data])

    async def list(self, package_name=None, page=None):
        if page is not None:
            return NS(
                items=[
                    self.item(p, n, f)
                    for p, names in self.data.items()
                    for n, f in names.items()
                ],
                pagination=NS(has_next=False),
            )
        package_name = package_name.replace(".", "-")
        if package_name not in self.data:
            raise NotFoundError(
                "Package not found",
                response=httpx.Response(
                    404, request=httpx.Request("GET", "https://fake.invalid")
                ),
                body={"code": "credential_not_found"},
            )
        return NS(
            data=[
                self.item(package_name, n, f)
                for n, f in self.data[package_name].items()
            ]
        )

    def item(self, package, name, fields):
        return NS(
            package_name=package,
            credential_name=name,
            fields=[NS(field_type=k, value=v) for k, v in fields.items()],
        )

    async def create(self, package_name, credential_name=None, fields=None):
        package_name = package_name.replace(".", "-")
        if credential_name is None:
            if package_name in self.data:
                raise BadRequestError(
                    "Package exists",
                    response=httpx.Response(
                        400, request=httpx.Request("POST", "https://fake.invalid")
                    ),
                    body={"code": "package_exists"},
                )
            self.data[package_name] = {}
        else:
            self.data[package_name][credential_name] = {
                f["field_type"]: f["value"] for f in fields
            }
            return NS(
                data=self.item(
                    package_name,
                    credential_name,
                    self.data[package_name][credential_name],
                ),
                message="ok",
                success=True,
            )

    async def delete(self, credential_name, *, package_name):
        package_name = package_name.replace(".", "-")
        del self.data[package_name][credential_name]


class Fields:
    def __init__(self, vault):
        self.vault = vault

    async def create(self, credential_name, *, package_name, field_type, value):
        package_name = package_name.replace(".", "-")
        fields = self.vault.data[package_name][credential_name]
        assert field_type not in fields
        fields[field_type] = value
        return NS(
            data=self.vault.item(package_name, credential_name, fields),
            message="ok",
            success=True,
        )

    async def update(self, field_type, *, package_name, credential_name, value):
        package_name = package_name.replace(".", "-")
        fields = self.vault.data[package_name][credential_name]
        assert field_type in fields
        fields[field_type] = value
        return NS(
            data=self.vault.item(package_name, credential_name, fields),
            message="ok",
            success=True,
        )

    async def delete(self, field_type, *, package_name, credential_name):
        package_name = package_name.replace(".", "-")
        del self.vault.data[package_name][credential_name][field_type]


def test_empty_credential_values_reach_sdk(monkeypatch):
    async def run():
        fake = FakeVault()
        monkeypatch.setattr(
            "mobilerun.core.credentials.cloud.cloud_client",
            lambda *a, **kw: NS(credentials=fake),
        )
        vault = CloudCredentials(api_key="dummy", base_url="https://example.invalid")
        await vault.save("app.test", "work", {"password": ""})
        assert fake.data["app-test"]["work"]["password"] == ""
        await vault.save("app.test", "work", {"email": ""})
        assert fake.data["app-test"]["work"]["email"] == ""
        await vault.update("app.test", "work", "password", "")
        assert fake.data["app-test"]["work"]["password"] == ""

    asyncio.run(run())


def test_empty_vault_field_does_not_break_list_or_type_secret(monkeypatch):
    async def run():
        fake = FakeVault()
        monkeypatch.setattr(
            "mobilerun.core.credentials.cloud.cloud_client",
            lambda *a, **kw: NS(credentials=fake),
        )
        driver = FakeDriver()
        async with fake_device(driver=driver) as device:
            vault = CloudCredentials(api_key="dummy", device=device)
            await vault.save("app.test", "work", {"email": "", "password": "canary"})
            assert await vault.list() == [
                {"package": "app.test", "name": "work", "fields": ["password"]}
            ]
            assert len(vault.secrets()) == 1
            await vault.type_secret("work", package="app.test")
            assert any(
                call[0] == "input_text" and call[1] == ("canary",)
                for call in driver.calls
            )

    asyncio.run(run())


def test_writes_create_update_delete_and_invalidate_cache(caplog, monkeypatch):
    async def run():
        fake = FakeVault()
        monkeypatch.setattr(
            "mobilerun.core.credentials.cloud.cloud_client",
            lambda *a, **kw: NS(credentials=fake),
        )
        vault = CloudCredentials(api_key="dummy", base_url="https://example.invalid")
        assert await vault.list() == []
        await vault.save("app.test", "work", {"password": Secret("hidden-value")})
        assert (await vault.list())[0] == {
            "package": "app.test",
            "name": "work",
            "fields": ["password"],
        }
        await vault.save(
            "app.test",
            "work",
            {
                "password": Secret("changed-value"),
                "email": Secret("a@example.com"),
            },
        )
        await vault.update("app.test", "work", "password", "last-value")
        item = (await vault.list())[0]
        assert set(item["fields"]) == {"password", "email"}
        assert fake.data["app-test"]["work"] == {
            "password": "last-value",
            "email": "a@example.com",
        }
        assert "last-value" not in repr(item)
        await vault.delete("app.test", "work", "email")
        assert (await vault.list())[0]["fields"] == ["password"]
        await vault.delete("app.test", "work")
        assert await vault.list() == []
        assert "hidden-value" not in caplog.text and "last-value" not in caplog.text

    asyncio.run(run())


def test_save_reuses_initialized_empty_package(monkeypatch):
    async def run():
        fake = FakeVault()
        fake.data["ai-mobilerun-smoke-test"] = {}
        monkeypatch.setattr(
            "mobilerun.core.credentials.cloud.cloud_client",
            lambda *a, **kw: NS(credentials=fake),
        )
        vault = CloudCredentials(api_key="dummy", base_url="https://example.invalid")
        await vault.save("ai.mobilerun.smoke.test", "work", {"password": "dummy-value"})
        assert [
            item["name"] for item in await vault.list("ai.mobilerun.smoke.test")
        ] == ["work"]
        await vault.delete("ai.mobilerun.smoke.test", "work")
        assert await vault.list("ai.mobilerun.smoke.test") == []

    asyncio.run(run())


def test_invalid_field_rejected_before_any_write(monkeypatch):
    async def run():
        fake = FakeVault()
        monkeypatch.setattr(
            "mobilerun.core.credentials.cloud.cloud_client",
            lambda *a, **kw: NS(credentials=fake),
        )
        vault = CloudCredentials(api_key="dummy", base_url="https://example.invalid")
        with pytest.raises(ValueError):
            await vault.save("app.test", "work", {"invalid": None})
        with pytest.raises(ValueError):
            await vault.update("app.test", "work", "invalid", None)
        assert fake.data == {}

    asyncio.run(run())


def test_package_read_uses_package_endpoint_after_save(monkeypatch):
    async def run():
        fake = FakeVault()
        monkeypatch.setattr(
            "mobilerun.core.credentials.cloud.cloud_client",
            lambda *a, **kw: NS(credentials=fake),
        )
        vault = CloudCredentials(api_key="dummy", base_url="https://example.invalid")
        await vault.list()
        await vault.save("app.test", "work", {"password": "dummy-value"})
        original_list = fake.list

        async def inconsistent_list(package_name=None, page=None):
            if page is not None:
                return NS(items=[], pagination=NS(has_next=False))
            return await original_list(package_name=package_name)

        fake.list = inconsistent_list

        async def hidden_packages():
            return NS(data=[])

        fake.list_all = hidden_packages
        assert [item["name"] for item in await vault.list("app.test")] == ["work"]

    asyncio.run(run())


def test_account_error_uses_detached_core_facts_without_original_sdk_response():
    from mobilerun_core import cloud_error_facts
    from mobilerun_core.errors import CloudRequestError

    facts = cloud_error_facts(
        rejection(422, {"code": "unsupported_country", "message": "account-canary"})
    )
    error = CloudErrorMapper.from_exception(CloudRequestError(facts), "Numbers.create")
    assert (error.status, error.request_id, error.code) == (
        422,
        None,
        "unsupported_number_country",
    )
    assert "account-canary" not in str(error)
