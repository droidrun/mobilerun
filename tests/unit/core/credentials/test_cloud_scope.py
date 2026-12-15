"""Cloud credential providers must never leave their configured package."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import Secret

from mobilerun.core.credentials import CloudCredentials
from mobilerun.errors.base import InvalidParameter
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.cloud_task import CloudCredentialReference
from mobilerun.models.credentials import VaultEntry, VaultField


@pytest.mark.anyio
async def test_scoped_listing_typing_and_task_reference():
    device = SimpleNamespace(type_secret=AsyncMock())
    provider = CloudCredentials("app.one", client=SimpleNamespace(), device=device)
    provider._vault.list = AsyncMock(side_effect=AssertionError("whole vault read"))
    provider._vault.list_package = AsyncMock(
        return_value=[
            VaultEntry("app-one", "login", [VaultField("password", Secret("secret"))])
        ]
    )
    assert await provider.list() == [
        {"package": "app.one", "name": "login", "fields": ["password"]}
    ]
    assert await provider.list("app.two") == []
    await provider.type_secret("login")
    assert device.type_secret.await_count == 1
    with pytest.raises(ToolInvocationError) as wrong:
        await provider.type_secret("login", package="app.two")
    with pytest.raises(ToolInvocationError) as missing:
        await provider.type_secret("missing")
    assert wrong.value.code == missing.value.code
    assert (await provider.cloud_task_inputs()).credential_references == (
        CloudCredentialReference("app.one", "login"),
    )
    provider._vault.list_package.assert_awaited_once_with("app.one")


@pytest.mark.parametrize("package", ["", "  "])
def test_rejects_empty_package(package):
    with pytest.raises(ValueError):
        CloudCredentials(package, client=SimpleNamespace())


@pytest.mark.anyio
@pytest.mark.parametrize(
    "operation,args",
    [
        ("save", ("other", "name", {"password": "x"})),
        ("update", ("other", "name", "password", "x")),
        ("delete", ("other", "name")),
    ],
)
async def test_writes_outside_package_are_rejected(operation, args):
    provider = CloudCredentials("app.one", client=SimpleNamespace())
    with pytest.raises(InvalidParameter, match="package"):
        await getattr(provider, operation)(*args)
