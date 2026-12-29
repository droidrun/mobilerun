"""The cloud vault as the CLI uses it: metadata and writes, no value cache."""

from __future__ import annotations

import builtins
from collections.abc import Mapping

from mobilerun_core import Secret

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.errors.cloud import CloudConflict, CloudResourceNotFound
from mobilerun.models.credentials import CredentialMetadata, VaultEntry
from mobilerun.utils.validation import validate_id

ONEPASSWORD = "onepassword"
METADATA_ONLY = {"values": "false"}


class _MetadataVault(Vault):
    """Vault reads that ask the owner for field types and links, never values."""

    async def metadata(self) -> builtins.list[VaultEntry]:
        async with self._request("Vault.list") as sdk:
            entries: builtins.list[VaultEntry] = []
            page = 1
            while True:
                response = await sdk.credentials.list(
                    page=page, extra_query=METADATA_ONLY
                )
                entries.extend(self._entry(item) for item in response.items)
                if not response.pagination.has_next:
                    return entries
                page += 1

    async def package_metadata(self, package: str) -> builtins.list[VaultEntry]:
        validate_id(package, "package")
        async with self._request("Vault.list_package") as sdk:
            response = await sdk.credentials.packages.list(
                package, extra_query=METADATA_ONLY
            )
            return self._package_entries(package, response.data)


class VaultStore:
    """List and write the credentials of the signed-in account."""

    def __init__(self) -> None:
        self._vault = _MetadataVault()

    async def list(self, package: str | None = None) -> list[CredentialMetadata]:
        """Return names and field types, never values."""
        if package is None:
            entries = await self._vault.metadata()
        else:
            entries = await self._list_package(package)
        return [self._metadata(entry, package) for entry in entries]

    async def save(
        self, package: str, name: str, fields: Mapping[str, str | Secret]
    ) -> None:
        self._vault.validate_fields(package, name, fields)
        existing = await self._find(package, name)
        if existing is None:
            await self._vault.save(package, name, fields)
            return
        existing_fields = {field.field_type for field in existing.fields}
        for field, value in fields.items():
            write = (
                self._vault.update
                if field in existing_fields
                else self._vault.create_field
            )
            await write(package, name, field, value)

    async def update(
        self, package: str, name: str, field: str, value: str | Secret
    ) -> None:
        self._vault.validate_field(package, name, field, value)
        await self._vault.update(package, name, field, value)

    async def delete(self, package: str, name: str, field: str | None = None) -> None:
        if field is None:
            await self._vault.delete(package, name)
        else:
            await self._vault.delete_field(package, name, field)

    async def _list_package(self, package: str) -> builtins.list[VaultEntry]:
        try:
            return await self._vault.package_metadata(package)
        except CloudResourceNotFound:
            return []

    async def _find(self, package: str, name: str) -> VaultEntry | None:
        """Return the saved credential, creating the package first when it is new."""
        try:
            entries = await self._vault.package_metadata(package)
        except CloudResourceNotFound:
            await self._create_package(package)
            return None
        return next((entry for entry in entries if entry.credential_name == name), None)

    async def _create_package(self, package: str) -> None:
        try:
            await self._vault.create_package(package)
        except CloudConflict:
            pass

    @staticmethod
    def _metadata(entry: VaultEntry, package: str | None) -> CredentialMetadata:
        metadata: CredentialMetadata = {
            "package": entry.package_name if package is None else package,
            "name": entry.credential_name,
            "fields": [field.field_type for field in entry.fields],
        }
        provider = entry.link.provider if entry.link else None
        if ONEPASSWORD in (entry.source, provider):
            metadata["source"] = "1password"
        return metadata
