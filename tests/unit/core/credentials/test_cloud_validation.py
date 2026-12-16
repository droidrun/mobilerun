import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.core.credentials import CloudCredentials
from mobilerun.errors.base import InvalidParameter


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stage", "failure"),
    [
        ("field", RuntimeError),
        ("cleanup", TimeoutError),
        ("field", asyncio.CancelledError),
    ],
)
async def test_create_keeps_credential_id_in_post_write_error_note(
    monkeypatch, stage, failure
):
    row = SimpleNamespace(
        package_name="example.app", credential_name="login", fields=[]
    )
    result = SimpleNamespace(data=row, message="ok", success=True)
    entries = SimpleNamespace(
        create=AsyncMock(return_value=result),
        fields=SimpleNamespace(create=AsyncMock(side_effect=failure)),
    )
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.credentials = SimpleNamespace(
        packages=SimpleNamespace(
            list=AsyncMock(
                return_value=SimpleNamespace(data=[row] if stage == "field" else [])
            ),
            credentials=entries,
        )
    )
    if stage == "cleanup":
        client.__aexit__.side_effect = failure
    monkeypatch.setattr(
        "mobilerun.clients.cloud.transport.client.cloud_client", lambda *_: client
    )

    with pytest.raises(failure) as error:
        await CloudCredentials.create(
            "example.app", "login", {"password": "value-canary"}
        )

    notes = "\n".join(getattr(error.value, "__notes__", ()))
    assert "example.app/login" in notes
    assert "value-canary" not in notes


def test_invalid_fields_never_write_or_expose_name():
    read = AsyncMock()
    client = SimpleNamespace(
        credentials=SimpleNamespace(packages=SimpleNamespace(list=read))
    )
    with pytest.raises(InvalidParameter) as error:

        asyncio.run(
            CloudCredentials.create(
                "example.app",
                "login",
                {"password": "value", "secret-canary": None},
                client=client,
            )
        )
    assert "secret-canary" not in str(error.value)
    read.assert_not_awaited()


def test_invalid_update_rejected_before_io():
    update = AsyncMock()
    client = SimpleNamespace(
        credentials=SimpleNamespace(
            packages=SimpleNamespace(
                credentials=SimpleNamespace(fields=SimpleNamespace(update=update))
            )
        )
    )
    with pytest.raises(InvalidParameter):

        asyncio.run(
            CloudCredentials("example.app", client=client).update(
                "login", "password", None
            )
        )
    update.assert_not_awaited()


def test_vault_validates_fields_without_a_request():
    with pytest.raises(InvalidParameter) as error:
        Vault.validate_fields("example.app", "login", {"secret-canary": None})
    assert "secret-canary" not in str(error.value)
    Vault.validate_fields("example.app", "login", {"password": "value"})
    Vault.validate_fields("example.app", "login", {"future-field": "value"})


def test_delete_credential_and_field_share_the_borrowed_client():
    async def run():

        delete_field = AsyncMock()
        delete = AsyncMock()
        close = AsyncMock()
        entries = SimpleNamespace(
            delete=delete, fields=SimpleNamespace(delete=delete_field)
        )
        client = SimpleNamespace(
            credentials=SimpleNamespace(packages=SimpleNamespace(credentials=entries)),
            close=close,
        )
        await CloudCredentials("example.app", client=client).delete("login", "password")
        await CloudCredentials("example.app", client=client).delete("login")
        delete_field.assert_awaited_once_with(
            "password", package_name="example.app", credential_name="login"
        )
        delete.assert_awaited_once_with("login", package_name="example.app")
        close.assert_not_awaited()

    asyncio.run(run())
