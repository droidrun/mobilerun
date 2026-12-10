import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import Secret

from mobilerun.clients.cloud.resources.secrets import Vault


@pytest.mark.parametrize(
    "operation", ["list", "list_package", "save", "create_field", "update"]
)
def test_vault_response_wraps_field_values_at_adapter_boundary(operation):
    value = "vault-response-canary"
    item = SimpleNamespace(
        package_name="pkg",
        credential_name="login",
        fields=[SimpleNamespace(field_type="password", value=value)],
        source="mobilerun",
        link=None,
    )
    sdk = AsyncMock()
    sdk.credentials.list.return_value = SimpleNamespace(
        items=[item], pagination=SimpleNamespace(has_next=False)
    )
    sdk.credentials.packages.list.return_value = SimpleNamespace(data=[item])
    response = SimpleNamespace(data=item, message="ok", success=True)
    credentials = sdk.credentials.packages.credentials
    credentials.create.return_value = response
    credentials.fields.create.return_value = response
    credentials.fields.update.return_value = response
    vault = Vault(client=sdk)

    async def run():
        if operation == "list":
            return (await vault.list())[0]
        if operation == "list_package":
            return (await vault.list_package("pkg"))[0]
        if operation == "save":
            return (await vault.save("pkg", "login", {"password": value})).data
        if operation == "create_field":
            return (await vault.create_field("pkg", "login", "password", value)).data
        return (await vault.update("pkg", "login", "password", value)).data

    result = asyncio.run(run())
    assert isinstance(result.fields[0].value, Secret)
    assert result.fields[0].value.reveal() == value
    assert value not in repr(result)
    assert value not in json.dumps(asdict(result), default=str)
