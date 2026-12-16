"""One package in a Mobilerun Cloud vault."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable

from mobilerun_core import AsyncDevice, Secret

from mobilerun.clients.cloud.resources.secrets import Vault
from mobilerun.clients.cloud.transport.client import AsyncMobilerun, cloud_client
from mobilerun.core.credentials.base import CredentialProvider
from mobilerun.errors.cloud import CloudResourceNotFound
from mobilerun.errors.credentials import CredentialFieldNotFound
from mobilerun.models.cloud_task import CloudCredentialReference, CloudTaskInputs
from mobilerun.models.credentials import Credential, CredentialMetadata, VaultEntry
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
