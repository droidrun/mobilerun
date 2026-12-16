"""One package in a Mobilerun Cloud vault."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Self

from mobilerun_core import AsyncDevice, Secret

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.clients.cloud.transport.client import (
    AsyncMobilerun,
    cloud_client,
    use_cloud_client,
)
from mobilerun.core.credentials.base import CredentialProvider
from mobilerun.errors.cloud import CloudConflict, CloudResourceNotFound
from mobilerun.errors.credentials import CredentialFieldNotFound
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.credentials import Credential, CredentialMetadata, VaultEntry
from mobilerun.utils.cloud.errors import account_call as _account_call
from mobilerun.utils.cloud.errors import resource_recovery
from mobilerun.utils.validation import validate_id


class CloudCredentials(CredentialProvider):
    """List and type credentials from one vault package."""

    is_cloud = True
    cloud_native = True

    def __init__(
        self,
        package: str,
        *,
        client: AsyncMobilerun | None = None,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> None:
        validate_id(package, "package")
        super().__init__(device=device, name=name)
        self._package = package
        self._client = client if client is not None else cloud_client()
        self._owns_client = client is None
        self._vault = Vault(client=self._client)
        self._entries: list[VaultEntry] | None = None
        self._lock = asyncio.Lock()

    @property
    def package(self) -> str:
        """The only vault package this provider can access."""
        return self._package

    async def _read_package(self, package: str | None = None) -> list[VaultEntry]:
        if package is not None and package != self.package:
            raise CredentialFieldNotFound("Credential package not found")
        async with self._lock:
            if self._entries is None:
                try:
                    entries = await self._vault.list_package(self.package)
                except CloudResourceNotFound:
                    entries = []
                self._entries = entries
            return self._entries

    async def _list_credentials(self, package: str | None = None) -> list[Credential]:
        return [
            Credential(
                self.package,
                row.credential_name,
                {field.field_type: field.value for field in row.fields},
            )
            for row in await self._read_package(package)
        ]

    async def _credential_metadata(
        self, package: str | None = None
    ) -> list[CredentialMetadata]:
        return [
            row.metadata(package=self.package)
            for row in await self._read_package(package)
        ]

    def _known_entries(self) -> Iterable[tuple[str, str | None]]:
        return ((row.credential_name, self.package) for row in self._entries or ())

    def secrets(self) -> tuple[Secret, ...]:
        """Return the values fetched from this package for screen masking."""
        values: list[Secret] = []
        for row in self._entries or ():
            for field in row.fields:
                if isinstance(field.value, Secret) and field.value not in values:
                    values.append(field.value)
        return tuple(values)

    async def cloud_task_inputs(self) -> CloudTaskInputs:
        """Refer to credentials in this package without exposing values."""
        return CloudTaskInputs(
            tuple(
                CloudCredentialReference(self.package, row.credential_name)
                for row in await self._read_package()
            )
        )

    async def on_close(self) -> None:
        if self._owns_client:
            await self._client.close()

    @classmethod
    async def list(
        cls, package: str | None = None, *, client: AsyncMobilerun | None = None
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

    @classmethod
    async def get(
        cls, package: str, credential_name: str, *, client: AsyncMobilerun | None = None
    ) -> CredentialMetadata:
        """Return metadata for one credential in a vault package."""
        rows = await _account_call(Vault(client=client).list_package(package))
        for row in rows:
            if row.credential_name == credential_name:
                return row.metadata(package=package)
        raise CloudResourceNotFound(operation="Retrieve credential", status=404)

    @classmethod
    async def included_available(
        cls, *, client: AsyncMobilerun | None = None
    ) -> int | None:
        """Return None: the vault has no plan quota or capacity endpoint (unlimited)."""
        return None

    @classmethod
    async def create(
        cls,
        package: str,
        credential_name: str,
        fields: Mapping[str, str | Secret],
        *,
        client: AsyncMobilerun | None = None,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> Self:
        """Save credential fields and return a provider bound to the vault package."""
        Vault.validate_fields(package, credential_name, fields)
        resource_id: str | None = None
        with resource_recovery("credential", lambda: resource_id):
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
                    (item for item in items if item.credential_name == credential_name),
                    None,
                )
                if existing is None:
                    await _account_call(vault.save(package, credential_name, fields))
                resource_id = f"{package}/{credential_name}"
                if existing is not None:
                    existing_fields = {item.field_type for item in existing.fields}
                    for field, value in fields.items():
                        operation = (
                            vault.update
                            if field in existing_fields
                            else vault.create_field
                        )
                        await _account_call(
                            operation(package, credential_name, field, value)
                        )
            return cls(package, client=client, device=device, name=name)

    async def update(
        self, credential_name: str, field: str, value: str | Secret
    ) -> None:
        """Update a field in this provider's package."""
        async with self._lock:
            self._entries = None
            await _account_call(
                self._vault.update(self.package, credential_name, field, value)
            )

    async def delete(self, credential_name: str, field: str | None = None) -> None:
        """Delete a credential or field in this provider's package."""
        async with self._lock:
            self._entries = None
            await _account_call(
                self._vault.delete(self.package, credential_name)
                if field is None
                else self._vault.delete_field(self.package, credential_name, field)
            )
