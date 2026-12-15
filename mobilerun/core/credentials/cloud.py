"""Mobilerun Cloud vault credentials, cached per provider instance."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from typing import get_args

from mobilerun_core import AsyncDevice, Secret

from mobilerun.clients.cloud.resources.secrets import FieldType, Vault
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, cloud_client
from mobilerun.core.credentials.base import CredentialProvider
from mobilerun.errors.base import InvalidParameter
from mobilerun.errors.cloud import CloudConflict, CloudResourceNotFound
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.credentials import Credential, CredentialMetadata
from mobilerun.utils.validation import validate_id

FIELD_ORDER = get_args(FieldType)
FIELD_TYPES = frozenset(FIELD_ORDER)


class CloudCredentials(CredentialProvider):
    """Use one vault package; writes must specify that same package."""

    is_cloud = True
    cloud_native = True

    async def cloud_task_inputs(self) -> CloudTaskInputs:
        """Refer to credentials in the scoped package without exposing values."""
        return CloudTaskInputs(
            tuple(
                CloudCredentialReference(self.package, item.name)
                for item in await self._list_credentials()
            )
        )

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
        self._cache: list[Credential] | None = None
        self._sources: set[str] = set()
        self._lock = asyncio.Lock()
        self._fetched_secrets: list[Secret] = []

    @property
    def package(self) -> str:
        """The only vault package available through this provider."""
        return self._package

    def secrets(self) -> tuple[Secret, ...]:
        """Return values fetched during this provider's lifetime."""
        return tuple(self._fetched_secrets)

    def _invalidate_cache(self) -> None:
        self._cache = None
        self._sources.clear()

    async def _list_credentials(self, package: str | None = None) -> list[Credential]:
        if package is not None and package != self.package:
            return []
        package = self.package
        async with self._lock:
            if self._cache is None:
                try:
                    response = await self._vault.list_package(package)
                except CloudResourceNotFound:
                    response = []
                for item in response:
                    if (
                        getattr(item, "source", None) == "onepassword"
                        or getattr(getattr(item, "link", None), "provider", None)
                        == "onepassword"
                    ):
                        self._sources.add(item.credential_name)
                self._cache = [
                    Credential(
                        package,
                        item.credential_name,
                        {entry.field_type: entry.value for entry in item.fields},
                    )
                    for item in response
                ]
                self._fetched_secrets.extend(
                    value
                    for item in self._cache
                    for value in item.fields.values()
                    if value not in self._fetched_secrets
                )
            return list(self._cache)

    def _known_entries(self) -> Iterable[tuple[str, str | None]]:
        yield from ((item.name, item.package) for item in self._cache or ())

    async def _credential_metadata(
        self, package: str | None = None
    ) -> list[CredentialMetadata]:
        items = await self._list_credentials(package)
        result: list[CredentialMetadata] = []
        for item in items:
            entry: CredentialMetadata = {
                "package": item.package,
                "name": item.name,
                "fields": list(item.fields),
            }
            if item.name in self._sources:
                entry["source"] = "1password"
            result.append(entry)
        return result

    async def save(
        self, package: str, name: str, fields: Mapping[str, str | Secret]
    ) -> None:
        if package != self.package:
            raise InvalidParameter("package", "use the provider's package")
        self._vault.validate_fields(package, name, fields)
        async with self._lock:
            try:
                try:
                    items = await self._vault.list_package(package)
                except CloudResourceNotFound:
                    try:
                        await self._vault.create_package(package)
                    except CloudConflict:
                        pass
                    items = []
                existing = next(
                    (item for item in items if item.credential_name == name), None
                )
                if existing is None:
                    await self._vault.save(package, name, fields)
                else:
                    existing_fields = {item.field_type for item in existing.fields}
                    for field, value in fields.items():
                        operation = (
                            self._vault.update
                            if field in existing_fields
                            else self._vault.create_field
                        )
                        await operation(package, name, field, value)
            finally:
                self._invalidate_cache()

    async def update(
        self, package: str, name: str, field: str, value: str | Secret
    ) -> None:
        if package != self.package:
            raise InvalidParameter("package", "use the provider's package")
        self._vault.validate_field(package, name, field, value)
        async with self._lock:
            try:
                await self._vault.update(package, name, field, value)
            finally:
                self._invalidate_cache()

    async def delete(self, package: str, name: str, field: str | None = None) -> None:
        if package != self.package:
            raise InvalidParameter("package", "use the provider's package")
        async with self._lock:
            try:
                if field is None:
                    await self._vault.delete(package, name)
                else:
                    await self._vault.delete_field(package, name, field)
            finally:
                self._invalidate_cache()

    async def on_close(self) -> None:
        if self._owns_client:
            await self._client.close()
