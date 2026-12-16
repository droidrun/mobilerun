"""Account-level vault metadata and credential writes."""

from collections.abc import AsyncIterator, Mapping

from mobilerun_core import AsyncDevice, Secret

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, use_cloud_client
from mobilerun.clients.cloud.transport.errors import account_call as _account_call
from mobilerun.clients.cloud.transport.errors import resource_recovery
from mobilerun.core.credentials.cloud import CloudCredentials
from mobilerun.errors.cloud import CloudConflict, CloudResourceNotFound
from mobilerun.models.credentials import CredentialMetadata


async def list_credentials(
    package: str | None = None, *, client: AsyncMobilerun | None = None
) -> AsyncIterator[CredentialMetadata]:
    """Yield metadata for all pages of the vault or for one package."""
    vault = Vault(client=client)
    try:
        rows = await _account_call(
            vault.list() if package is None else vault.list_package(package)
        )
    except CloudResourceNotFound:
        if package is None:
            raise
        return
    for row in rows:
        yield row.metadata(package=package)


async def create_credential(
    package: str,
    credential_name: str,
    fields: Mapping[str, str | Secret],
    *,
    client: AsyncMobilerun | None = None,
    device: AsyncDevice | None = None,
    name: str | None = None,
) -> CloudCredentials:
    """Save credential fields and return a provider bound to the vault package."""
    Vault.validate_fields(package, credential_name, fields)
    async with use_cloud_client(client, None, None) as sdk:
        vault = Vault(client=sdk)
        try:
            items = await _account_call(vault.list_package(package))
        except CloudResourceNotFound:
            try:
                await _account_call(vault.create_package(package))
            except CloudConflict:
                pass
            items = []
        existing = next(
            (item for item in items if item.credential_name == credential_name), None
        )
        if existing is None:
            await _account_call(vault.save(package, credential_name, fields))
        else:
            existing_fields = {item.field_type for item in existing.fields}
            for field, value in fields.items():
                operation = (
                    vault.update if field in existing_fields else vault.create_field
                )
                await _account_call(operation(package, credential_name, field, value))
    with resource_recovery("credential", lambda: f"{package}/{credential_name}"):
        return CloudCredentials(package, client=client, device=device, name=name)


async def update_credential(
    package: str,
    name: str,
    field: str,
    value: str | Secret,
    *,
    client: AsyncMobilerun | None = None,
) -> None:
    """Update an existing credential field."""
    await _account_call(Vault(client=client).update(package, name, field, value))


async def delete_credential(
    package: str,
    name: str,
    field: str | None = None,
    *,
    client: AsyncMobilerun | None = None,
) -> None:
    """Delete an entire credential or one field."""
    vault = Vault(client=client)
    await _account_call(
        vault.delete(package, name)
        if field is None
        else vault.delete_field(package, name, field)
    )
