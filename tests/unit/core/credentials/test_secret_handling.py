"""Credential metadata, scoping, and cloud pagination."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from mobilerun_core import Secret
from mobilerun_core.domains import DictCredentials, masking_secrets

from mobilerun.cli.base.vault_store import VaultStore
from mobilerun.core.credentials.store import LocalCredentialStore


@pytest.mark.anyio
async def test_credential_mapping_copies_nested_fields_and_keeps_scopes():
    fields = {"username": "fixture-user"}
    vault = DictCredentials(
        {"flat": "fixture-password", None: {"general": fields}, "pkg": {"app": fields}}
    )
    fields["username"] = "changed"
    records = [item async for item in vault.list()]
    assert [item.id for item in records] == ["/flat", "/general", "pkg/app"]
    assert masking_secrets(vault) == (
        Secret("fixture-password"),
        Secret("fixture-user"),
        Secret("fixture-user"),
    )


@pytest.mark.parametrize("kind", ["dict", "file"])
def test_local_fields_are_not_plain_strings(kind, tmp_path):
    if kind == "file":
        path = tmp_path / "credentials.json"
        path.write_text(json.dumps({"login": "password-canary"}))
        path.chmod(0o600)
        vault = LocalCredentialStore(path).credentials()
    else:
        vault = DictCredentials({"login": "password-canary"})
    record = asyncio.run(vault.get("/login"))
    assert masking_secrets(record) == (Secret("password-canary"),)
    assert "password-canary" not in repr(record.info)
    assert "password-canary" not in repr(record)
    with pytest.raises(TypeError):
        json.dumps(masking_secrets(record))


def test_cloud_listing_paginates_and_uses_the_login_key(monkeypatch):
    calls = []

    async def list_page(*, page, extra_query):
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

    async def list_package(package, extra_query):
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

    class Client(SimpleNamespace):
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    client = Client(
        credentials=SimpleNamespace(
            list=list_page, packages=SimpleNamespace(list=list_package)
        )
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
    store = VaultStore()

    async def run():
        rows = await store.list()
        assert [row["package"] for row in rows] == ["com.app1", "com.app2"]
        assert [row.get("source") for row in rows] == [None, "1password"]
        assert (await store.list("com.app2"))[0]["name"] == "work"
        assert all(
            "private-value" not in repr(row) for row in [*rows, *await store.list()]
        )

    asyncio.run(run())
    assert calls == [1, 2, 1, 2]
    assert (
        constructor
        == [{"api_key": "fake-login-key", "base_url": "https://fake.invalid"}] * 3
    )
