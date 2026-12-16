"""One provider can never read or type another vault package's credentials."""

from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import Secret

from mobilerun.core.credentials import CloudCredentials, account
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.models.cloud_task import CloudCredentialReference


@pytest.mark.anyio
async def test_package_scope_applies_to_typing_listing_masking_and_task_references():
    package_read = AsyncMock(
        return_value=NS(
            data=[
                NS(
                    package_name="app-one",
                    credential_name="login",
                    fields=[
                        NS(field_type="password", value="only-this"),
                        NS(field_type="email", value=""),
                    ],
                    source="onepassword",
                ),
                NS(
                    package_name="app-two",
                    credential_name="other",
                    fields=[
                        NS(field_type="password", value="never-use-this"),
                    ],
                ),
            ]
        )
    )
    account_read = AsyncMock(side_effect=AssertionError("whole vault read"))
    client = NS(credentials=NS(list=account_read, packages=NS(list=package_read)))
    device = NS(type_secret=AsyncMock())
    vault = CloudCredentials("app.one", client=client, device=device)
    try:
        for package in ("app.two", "app-one"):
            with pytest.raises(ToolInvocationError) as wrong_list:
                await vault.list(package)
            assert wrong_list.value.code == "CredentialFieldNotFound"
            with pytest.raises(ToolInvocationError) as wrong:
                await vault.type_secret("login", package=package)
            assert wrong.value.code == "CredentialFieldNotFound"
        package_read.assert_not_awaited()

        assert await vault.list() == [
            {
                "package": "app.one",
                "name": "login",
                "fields": ["password"],
                "source": "1password",
            }
        ]
        await vault.type_secret("login", package="app.one")
        device.type_secret.assert_awaited_once_with(Secret("only-this"))
        assert vault.secrets() == (Secret("only-this"),)
        assert (await vault.cloud_task_inputs()).credential_references == (
            CloudCredentialReference("app.one", "login"),
        )
    finally:
        await vault.close()
    package_read.assert_awaited_once_with("app.one")
    account_read.assert_not_awaited()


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
    assert [
        row async for row in account.list_credentials("app.one", client=client)
    ] == [
        {"package": "app.one", "name": "mine", "fields": []},
    ]


@pytest.mark.anyio
async def test_account_writes_leave_the_injected_client_open():
    row = NS(package_name="app-one", credential_name="mine", fields=[])
    response = NS(data=row, message="ok", success=True)
    create = AsyncMock(return_value=response)
    update = AsyncMock(return_value=response)
    delete = AsyncMock()
    client = NS(
        close=AsyncMock(),
        __aexit__=AsyncMock(),
        credentials=NS(
            packages=NS(
                list=AsyncMock(return_value=NS(data=[])),
                credentials=NS(create=create, delete=delete, fields=NS(update=update)),
            )
        ),
    )
    provider = await account.create_credential(
        "app.one", "mine", {"password": "fake"}, client=client
    )
    assert isinstance(provider, CloudCredentials)
    assert provider.package == "app.one"
    await provider.close()
    await account.update_credential(
        "app.one", "mine", "password", "replacement", client=client
    )
    await account.delete_credential("app.one", "mine", client=client)
    create.assert_awaited_once()
    update.assert_awaited_once()
    delete.assert_awaited_once()
    client.close.assert_not_awaited()
    client.__aexit__.assert_not_awaited()


@pytest.mark.parametrize("package", ["", "   "])
def test_empty_package_is_rejected_before_credentials_are_resolved(package):
    with pytest.raises(ValueError):
        CloudCredentials(package)
