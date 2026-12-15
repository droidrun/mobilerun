"""Mobilerun Cloud vault credentials, cached per provider instance."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from typing import get_args

from mobilerun_core import AsyncDevice, Secret

from mobilerun.clients.cloud.resources.secrets import FieldType, Vault
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, cloud_client
from mobilerun.core.credentials.dict import DictCredentials
from mobilerun.errors.cloud import CloudConflict, CloudResourceNotFound
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.credentials import Credential, CredentialMetadata

FIELD_ORDER = get_args(FieldType)
FIELD_TYPES = frozenset(FIELD_ORDER)


class CloudCredentials(DictCredentials):
    is_cloud = True
    cloud_native = True

    async def cloud_task_inputs(self) -> CloudTaskInputs:
        return CloudTaskInputs(
            tuple(
                CloudCredentialReference(
                    self._package_names.get(
                        item.package.replace(".", "-"), item.package
                    ),
                    item.name,
                )
                for item in await self._list_credentials()
                if item.package is not None
            )
        )

    def __init__(
        self,
        *,
        client: AsyncMobilerun | None = None,
        device: AsyncDevice | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__({}, device=device, name=name)
        self._client = client if client is not None else cloud_client()
        self._owns_client = client is None
        self._vault = Vault(client=self._client)
        self._loaded = False
        self._package_cache = {}
        self._package_names: dict[str, str] = {}
        self._sources: dict[tuple[str, str], str] = {}
        self._lock = asyncio.Lock()
        self._fetched_secrets: list[Secret] = []

    def secrets(self) -> tuple[Secret, ...]:
        """Return values fetched during this provider's lifetime."""
        return tuple(self._fetched_secrets)

    def _invalidate_cache(self) -> None:
        self._loaded = False
        self._credentials = []
        self._package_cache.clear()

    async def _list_credentials(self, package: str | None = None) -> list[Credential]:
        async with self._lock:
            if package is not None:
                if "." in package:
                    self._package_names[package.replace(".", "-")] = package
                if package not in self._package_cache:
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
                            self._sources[
                                (package.replace(".", "-"), item.credential_name)
                            ] = "1password"
                    self._package_cache[package] = [
                        Credential(
                            package,
                            item.credential_name,
                            {entry.field_type: entry.value for entry in item.fields},
                        )
                        for item in response
                    ]
                    self._fetched_secrets.extend(
                        value
                        for item in self._package_cache[package]
                        for value in item.fields.values()
                        if value not in self._fetched_secrets
                    )
                return list(self._package_cache[package])
            if not self._loaded:
                items = await self._vault.list()
                self._sources = {
                    (
                        item.package_name.replace(".", "-"),
                        item.credential_name,
                    ): "1password"
                    for item in items
                    if getattr(item, "source", None) == "onepassword"
                    or getattr(getattr(item, "link", None), "provider", None)
                    == "onepassword"
                }
                self._credentials = [
                    Credential(
                        item.package_name,
                        item.credential_name,
                        {entry.field_type: entry.value for entry in item.fields},
                    )
                    for item in items
                ]
                for item in self._credentials:
                    for value in item.fields.values():
                        if value not in self._fetched_secrets:
                            self._fetched_secrets.append(value)
                self._loaded = True
        return await super()._list_credentials(package)

    def _known_entries(self) -> Iterable[tuple[str, str | None]]:
        yield from super()._known_entries()
        for credentials in self._package_cache.values():
            yield from ((item.name, item.package) for item in credentials)

    async def _credential_metadata(
        self, package: str | None = None
    ) -> list[CredentialMetadata]:
        items = await self._list_credentials(package)
        result: list[CredentialMetadata] = []
        for item in items:
            slug = (item.package or "").replace(".", "-")
            entry: CredentialMetadata = {
                "package": self._package_names.get(slug, item.package),
                "name": item.name,
                "fields": list(item.fields),
            }
            if (slug, item.name) in self._sources:
                entry["source"] = self._sources[(slug, item.name)]
            result.append(entry)
        return result

    async def save(
        self, package: str, name: str, fields: Mapping[str, str | Secret]
    ) -> None:
        self._vault.validate_fields(package, name, fields)
        if "." in package:
            self._package_names[package.replace(".", "-")] = package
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
        self._vault.validate_field(package, name, field, value)
        async with self._lock:
            try:
                await self._vault.update(package, name, field, value)
            finally:
                self._invalidate_cache()

    async def delete(self, package: str, name: str, field: str | None = None) -> None:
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
