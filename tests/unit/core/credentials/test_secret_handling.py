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


def test_cloud_package_cached_and_login_key(monkeypatch):
    calls = []

    async def list_package(package):
        calls.append(package)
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
    provider = CloudCredentials("com.app2")

    async def run():
        assert len(await provider.list()) == 1
        assert (await provider.list("com.app2"))[0]["name"] == "work"
        for package in (None, "com.app2"):
            for record in await provider._list_credentials(package):
                assert record.fields == {"password": Secret("private-value")}
        assert provider.secrets() == (Secret("private-value"),)
        await provider.close()

    asyncio.run(run())
    assert calls == ["com.app2"]
    assert constructor == [
        {"api_key": "fake-login-key", "base_url": "https://fake.invalid"}
    ]


def test_account_list_exposes_metadata_only_and_hides_empty_fields():
    async def run():
        from mobilerun.core.credentials import account

        async def list_page(*, page):
            return SimpleNamespace(
                items=[
                    SimpleNamespace(
                        package_name=f"app-{page}",
                        credential_name="work",
                        fields=[
                            SimpleNamespace(field_type="email", value=""),
                            SimpleNamespace(
                                field_type="password", value="vault-canary"
                            ),
                        ],
                        source="onepassword" if page == 2 else "mobilerun",
                    )
                ],
                pagination=SimpleNamespace(has_next=page == 1),
            )

        client = SimpleNamespace(credentials=SimpleNamespace(list=list_page))
        assert [row async for row in account.list_credentials(client=client)] == [
            {"package": "app-1", "name": "work", "fields": ["password"]},
            {
                "package": "app-2",
                "name": "work",
                "fields": ["password"],
                "source": "1password",
            },
        ]

    asyncio.run(run())
