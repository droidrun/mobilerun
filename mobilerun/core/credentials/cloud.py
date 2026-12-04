"""Mobilerun Cloud vault credentials, cached per provider instance."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Iterable
from typing import cast, get_args

from mobilerun_core import AsyncDevice

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.clients.cloud.client import cloud_client
from mobilerun.clients.cloud.secrets import FieldType, Vault
from mobilerun.core.credentials.dict import DictCredentials
from mobilerun.errors.base import is_value_safe
from mobilerun.errors.cloud import CloudConflict, CloudResourceNotFound
from mobilerun.models.billing import Billing
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.credentials import Credential, CredentialMetadata
from mobilerun.utils.redaction import redact, secret_scope

FIELD_ORDER = get_args(FieldType)
FIELD_TYPES = frozenset(FIELD_ORDER)


class CloudCredentials(DictCredentials):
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
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        device: AsyncDevice | None = None,
        billing: Billing | str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__({}, device=device, name=name)
        self._billing = BillingPolicy(billing).require(
            Billing.NO_COMMERCE, "cloud_client"
        )
        self._client = cloud_client(api_key, base_url, billing=self._billing)
        self._vault = Vault(client=self._client, billing=self._billing)
        self._loaded = False
        self._package_cache = {}
        self._package_names: dict[str, str] = {}
        self._sources: dict[tuple[str, str], str] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    async def _write_secret_values(
        operation: Awaitable[object], values: Iterable[str]
    ) -> None:
        with secret_scope(*values):
            try:
                await operation
                return
            except Exception as exc:
                message = redact(str(exc))
                if is_value_safe(exc) and message == str(exc):
                    sanitized = exc
                    sanitized.__cause__ = sanitized.__context__ = None
                    sanitized.__notes__ = []
                else:
                    try:
                        sanitized = type(exc)(message)
                    except Exception:
                        sanitized = RuntimeError(message)
            raise sanitized from None

    @staticmethod
    def _validate_field(field: str) -> FieldType:
        if field not in FIELD_TYPES:
            raise ValueError(
                f"Invalid credential field type {field!r}; expected one of: {', '.join(sorted(FIELD_TYPES))}"
            )
        # Membership validates the external string against the SDK union.
        return cast(FieldType, field)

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

    async def save(self, package: str, name: str, fields: dict[str, str]) -> None:
        if "." in package:
            self._package_names[package.replace(".", "-")] = package
        validated_fields: dict[FieldType, str] = {
            self._validate_field(field): value for field, value in fields.items()
        }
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
                    await self._write_secret_values(
                        self._vault.save(package, name, validated_fields),
                        validated_fields.values(),
                    )
                else:
                    existing_fields = {item.field_type for item in existing.fields}
                    for field, value in validated_fields.items():
                        operation = (
                            self._vault.update
                            if field in existing_fields
                            else self._vault.create_field
                        )
                        await self._write_secret_values(
                            operation(package, name, field, value),
                            (value,),
                        )
            finally:
                self._invalidate_cache()

    async def update(self, package: str, name: str, field: str, value: str) -> None:
        validated_field = self._validate_field(field)
        async with self._lock:
            try:
                await self._write_secret_values(
                    self._vault.update(package, name, validated_field, value),
                    (value,),
                )
            finally:
                self._invalidate_cache()

    async def delete(self, package: str, name: str, field: str | None = None) -> None:
        validated_field = self._validate_field(field) if field is not None else None
        async with self._lock:
            try:
                if validated_field is None:
                    await self._vault.delete(package, name)
                else:
                    await self._vault.delete_field(package, name, validated_field)
            finally:
                self._invalidate_cache()

    async def on_close(self) -> None:
        await self._client.close()
