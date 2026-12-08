"""Bound vault SDK operations; package and cache policy belongs to core."""

import builtins
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from mobilerun_sdk.types.credential_list_response import Item
from mobilerun_sdk.types.credentials.package_create_response import (
    PackageCreateResponse,
)
from mobilerun_sdk.types.credentials.package_list_response import Data
from mobilerun_sdk.types.credentials.packages.credential_create_response import (
    CredentialCreateResponse,
)
from mobilerun_sdk.types.credentials.packages.credential_delete_response import (
    CredentialDeleteResponse,
)
from mobilerun_sdk.types.credentials.packages.credentials.field_create_response import (
    FieldCreateResponse,
)
from mobilerun_sdk.types.credentials.packages.credentials.field_delete_response import (
    FieldDeleteResponse,
)
from mobilerun_sdk.types.credentials.packages.credentials.field_update_response import (
    FieldUpdateResponse,
)

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.errors import CloudAPIError
from mobilerun.models.billing import Billing
from mobilerun.utils.redaction import secret_scope

FieldType = Literal[
    "email",
    "username",
    "password",
    "api_token",
    "phone_number",
    "two_factor_secret",
    "backup_codes",
]


class Vault(CloudResource):
    """Operate on the credential vault of one cloud account."""

    @staticmethod
    @contextmanager
    def _secret_write(*values: str) -> Iterator[None]:
        with secret_scope(*values):
            try:
                yield
            except CloudAPIError as error:
                # The shared boundary mapped the error; its raw SDK cause can echo values.
                error.__cause__ = error.__context__ = None
                raise

    async def list(self, *, billing: Billing | str | None = None) -> list[Item]:
        """List all credential pages."""
        mode = self._authorize("Vault.list", billing)
        async with self._request("Vault.list", mode) as sdk:
            items, page = [], 1
            while True:
                response = await sdk.credentials.list(page=page)
                items.extend(response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def list_package(
        self, package: str, *, billing: Billing | str | None = None
    ) -> builtins.list[Data]:
        """List credentials in one package."""
        mode = self._authorize("Vault.list_package", billing)
        async with self._request("Vault.list_package", mode) as sdk:
            return (await sdk.credentials.packages.list(package)).data

    async def create_package(
        self, package: str, *, billing: Billing | str | None = None
    ) -> PackageCreateResponse:
        """Create a vault package."""
        mode = self._authorize("Vault.create_package", billing)
        async with self._request("Vault.create_package", mode) as sdk:
            return await sdk.credentials.packages.create(package_name=package)

    async def save(
        self,
        package: str,
        name: str,
        fields: dict[FieldType, str],
        *,
        billing: Billing | str | None = None,
    ) -> CredentialCreateResponse:
        """Save a credential in an existing package."""
        mode = self._authorize("Vault.save", billing)
        with self._secret_write(*fields.values()):
            async with self._request("Vault.save", mode) as sdk:
                return await sdk.credentials.packages.credentials.create(
                    package,
                    credential_name=name,
                    fields=[
                        {"field_type": key, "value": value}
                        for key, value in fields.items()
                    ],
                )

    async def create_field(
        self,
        package: str,
        name: str,
        field: FieldType,
        value: str,
        *,
        billing: Billing | str | None = None,
    ) -> FieldCreateResponse:
        """Add a credential field."""
        mode = self._authorize("Vault.create_field", billing)
        with self._secret_write(value):
            async with self._request("Vault.create_field", mode) as sdk:
                return await sdk.credentials.packages.credentials.fields.create(
                    name, package_name=package, field_type=field, value=value
                )

    async def update(
        self,
        package: str,
        name: str,
        field: FieldType,
        value: str,
        *,
        billing: Billing | str | None = None,
    ) -> FieldUpdateResponse:
        """Update a credential field."""
        mode = self._authorize("Vault.update", billing)
        with self._secret_write(value):
            async with self._request("Vault.update", mode) as sdk:
                return await sdk.credentials.packages.credentials.fields.update(
                    field, package_name=package, credential_name=name, value=value
                )

    async def delete(
        self, package: str, name: str, *, billing: Billing | str | None = None
    ) -> CredentialDeleteResponse:
        """Delete a credential."""
        mode = self._authorize("Vault.delete", billing)
        async with self._request("Vault.delete", mode) as sdk:
            return await sdk.credentials.packages.credentials.delete(
                name, package_name=package
            )

    async def delete_field(
        self,
        package: str,
        name: str,
        field: FieldType,
        *,
        billing: Billing | str | None = None,
    ) -> FieldDeleteResponse:
        """Delete one credential field."""
        mode = self._authorize("Vault.delete_field", billing)
        async with self._request("Vault.delete_field", mode) as sdk:
            return await sdk.credentials.packages.credentials.fields.delete(
                field, package_name=package, credential_name=name
            )
