import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.errors.base import InvalidParameter


def test_invalid_fields_never_write_or_expose_name():
    read = AsyncMock()
    client = SimpleNamespace(
        credentials=SimpleNamespace(packages=SimpleNamespace(list=read))
    )
    with pytest.raises(InvalidParameter) as error:
        from mobilerun.core.credentials import account

        asyncio.run(
            account.create_credential(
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
        from mobilerun.core.credentials import account

        asyncio.run(
            account.update_credential(
                "example.app", "login", "password", None, client=client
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
        from mobilerun.core.credentials import account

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
        await account.delete_credential(
            "example.app", "login", "password", client=client
        )
        await account.delete_credential("example.app", "login", client=client)
        delete_field.assert_awaited_once_with(
            "password", package_name="example.app", credential_name="login"
        )
        delete.assert_awaited_once_with("login", package_name="example.app")
        close.assert_not_awaited()

    asyncio.run(run())
