"""Credential metadata, scoping, and cloud pagination."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import Secret

from mobilerun.core.credentials import (
    CloudCredentials,
    DictCredentials,
    FileCredentials,
)
from mobilerun.models.credentials import Credential


def test_credential_mapping_copies_nested_fields_and_keeps_scopes():
    fields = {"username": "fixture-user"}
    records = Credential.from_mapping(
        {"flat": "fixture-password", None: {"general": fields}, "pkg": {"app": fields}}
    )
    fields["username"] = "changed"
    assert records == [
        Credential(None, "flat", {"password": "fixture-password"}),
        Credential(None, "general", {"username": "fixture-user"}),
        Credential("pkg", "app", {"username": "fixture-user"}),
    ]


@pytest.mark.parametrize("kind", ["dict", "file"])
def test_local_fields_are_not_plain_strings(kind, tmp_path):
    if kind == "file":
        path = tmp_path / "credentials.json"
        path.write_text(json.dumps({"login": "password-canary"}))
        path.chmod(0o600)
        vault = FileCredentials(path)
    else:
        vault = DictCredentials({"login": "password-canary"})
    (record,) = asyncio.run(vault._list_credentials())
    assert record.fields == {"password": Secret("password-canary")}
    assert "password-canary" not in str(record.fields["password"])
    assert "password-canary" not in repr(record.fields)
    with pytest.raises(TypeError):
        json.dumps(record.fields)


def test_vault_list_fetches_all_pages():
    from mobilerun.clients.cloud.resources.secrets import Vault

    calls = []

    async def list_page(*, page):
        calls.append(page)
        return SimpleNamespace(
            items=[
                SimpleNamespace(
                    package_name=f"com.app{page}",
                    credential_name="work",
                    fields=[
                        SimpleNamespace(field_type="password", value="private-value")
                    ],
                    source="mobilerun" if page == 1 else "onepassword",
                )
            ],
            pagination=SimpleNamespace(has_next=page < 2),
        )

    client = SimpleNamespace(credentials=SimpleNamespace(list=list_page))
    items = asyncio.run(Vault(client=client).list())
    assert [item.package_name for item in items] == ["com.app1", "com.app2"]
    assert calls == [1, 2]


def test_cloud_scoped_cache_and_login_key(monkeypatch):
    async def list_package(package):
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    package_name=package,
                    credential_name="work",
                    fields=[
                        SimpleNamespace(field_type="password", value="private-value")
                    ],
                )
            ]
        )

    client = SimpleNamespace(
        credentials=SimpleNamespace(packages=SimpleNamespace(list=list_package)),
        close=AsyncMock(),
    )
    constructor = []

    def make_client(**kwargs):
        constructor.append(kwargs)
        return client

    from mobilerun.clients.cloud.transport import client as transport

    monkeypatch.setattr(transport, "_GuardedCloudClient", make_client)
    monkeypatch.setattr(
        transport.LoginStore, "resolve_api_key", lambda self: "fake-login-key"
    )
    monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", "https://fake.invalid")
    provider = CloudCredentials("app")

    async def run():
        assert len(await provider.list()) == 1
        assert await provider.list("com.app2") == []
        for package in (None, "app"):
            for record in await provider._list_credentials(package):
                assert record.fields == {"password": Secret("private-value")}
        provider._invalidate_cache()
        assert Secret("private-value") in provider.secrets()
        await provider._list_credentials()
        await provider._list_credentials("com.app2")
        assert len(provider.secrets()) == 1
        await provider.close()

    asyncio.run(run())
    assert constructor == [
        {"api_key": "fake-login-key", "base_url": "https://fake.invalid"}
    ]
