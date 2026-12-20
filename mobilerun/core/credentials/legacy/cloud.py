"""Cloud vault extension using metadata and protected Core input."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from http import HTTPStatus

from mobilerun_core import CloudLifecycleError, Credentials, Device, Secret
from mobilerun_core.domains import Credential as CoreCredential

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.core.credentials.legacy.dict import DictCredentials
from mobilerun.errors.cloud import CloudConflict
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.credentials import Credential, CredentialMetadata


class CloudCredentials(DictCredentials):
    """List names and field types. Only Core may read a value for input."""

    cloud_native = True

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        device: Device | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__({}, device=device, name=name)
        self._client = cloud_client(api_key, base_url)
        self._vault = Vault(client=self._client)
        self._lock = asyncio.Lock()
        self._known: set[tuple[str, str]] = set()

    def check_capture(self, device: Device, *, mask: bool) -> None:
        super().check_capture(device, mask=mask)
        if mask:
            raise ValueError("Screen masking cannot cover cloud vault values")

    def _known_entries(self) -> Iterable[tuple[str, str | None]]:
        return self._known

    async def _entries(
        self, package: str | None, *, create: bool = False
    ) -> list[tuple[CredentialMetadata, Credential | CoreCredential]]:
        entries: list[tuple[CredentialMetadata, Credential | CoreCredential]] = []
        try:
            credentials = Credentials(client=self._client)
            async for handle in credentials.list(package_name=package):
                info = handle.info
                if info is None or not hasattr(info, "fields"):
                    raise ValueError("Missing credential metadata")
                meta: CredentialMetadata = {
                    "name": handle.id,
                    "package": handle.package_name,
                    "fields": [field.field_type for field in info.fields],
                }
                if handle.source == "onepassword":
                    meta["source"] = "1password"
                entries.append((meta, handle))
        except CloudLifecycleError as error:
            if package is None or error.status_code != HTTPStatus.NOT_FOUND:
                raise
            if create:
                try:
                    await self._vault.create_package(package)
                except CloudConflict:
                    pass
        if package is None:
            self._known.clear()
        else:
            self._known = {pair for pair in self._known if pair[1] != package}
        self._known.update(
            (m["name"], m["package"]) for m, _ in entries if m["package"] is not None
        )
        return entries

    async def cloud_task_inputs(self) -> CloudTaskInputs:
        return CloudTaskInputs(
            tuple(
                CloudCredentialReference(meta["package"], meta["name"])
                for meta in await self._credential_metadata()
                if meta["package"] is not None
            )
        )

    async def save(
        self, package: str, name: str, fields: Mapping[str, str | Secret]
    ) -> None:
        self._vault.validate_fields(package, name, fields)
        async with self._lock:
            entries = await self._entries(package, create=True)
            matches = [meta for meta, _ in entries if meta["name"] == name]
            if len(matches) > 1:
                raise ValueError("Ambiguous credential")
            if not matches:
                await self._vault.save(package, name, fields)
                return
            for field, value in fields.items():
                write = (
                    self._vault.update
                    if field in matches[0]["fields"]
                    else self._vault.create_field
                )
                await write(package, name, field, value)

    async def update(
        self, package: str, name: str, field: str, value: str | Secret
    ) -> None:
        async with self._lock:
            await self._vault.update(package, name, field, value)

    async def delete(self, package: str, name: str, field: str | None = None) -> None:
        async with self._lock:
            if field is None:
                await self._vault.delete(package, name)
                self._known.discard((name, package))
            else:
                await self._vault.delete_field(package, name, field)

    async def on_close(self) -> None:
        await self._client.close()
