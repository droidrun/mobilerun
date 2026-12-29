"""Package-scoped vault reads ignore foreign rows."""

from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from mobilerun.cli.base.vault_store import VaultStore
from mobilerun.clients.cloud.resources.secrets import Vault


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
