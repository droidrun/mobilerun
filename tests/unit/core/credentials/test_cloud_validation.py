import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.core.credentials.cloud import CloudCredentials
from mobilerun.errors.base import InvalidParameter


def test_invalid_fields_never_write_or_expose_name():
    credentials = CloudCredentials("example.app", client=SimpleNamespace())
    credentials._vault.list_package = AsyncMock()
    with pytest.raises(InvalidParameter) as error:
        asyncio.run(
            credentials.save(
                "example.app", "login", {"password": "value", "secret-canary": None}
            )
        )
    assert "secret-canary" not in str(error.value)
    credentials._vault.list_package.assert_not_awaited()


def test_invalid_update_rejected_before_io():
    credentials = CloudCredentials("example.app", client=SimpleNamespace())
    update = AsyncMock()
    credentials._vault = Vault(
        client=SimpleNamespace(
            credentials=SimpleNamespace(
                packages=SimpleNamespace(
                    credentials=SimpleNamespace(fields=SimpleNamespace(update=update))
                )
            )
        )
    )
    with pytest.raises(InvalidParameter):
        asyncio.run(credentials.update("example.app", "login", "password", None))
    update.assert_not_awaited()


def test_vault_validates_fields_without_a_request():
    with pytest.raises(InvalidParameter) as error:
        Vault.validate_fields("example.app", "login", {"secret-canary": None})
    assert "secret-canary" not in str(error.value)
    Vault.validate_fields("example.app", "login", {"password": "value"})
    Vault.validate_fields("example.app", "login", {"future-field": "value"})
