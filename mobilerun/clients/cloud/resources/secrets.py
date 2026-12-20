"""Bound vault SDK operations; package and cache policy belongs to core."""

import builtins
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Literal, cast

from mobilerun_core import Secret
from mobilerun_sdk.types.credential_list_response import Item as ListedCredential
from mobilerun_sdk.types.credentials.package_create_response import (
    PackageCreateResponse,
)
from mobilerun_sdk.types.credentials.package_list_response import (
    Data as PackageCredential,
)
from mobilerun_sdk.types.credentials.packages.credential_create_response import (
    Data as CreatedCredential,
)
from mobilerun_sdk.types.credentials.packages.credential_delete_response import (
    CredentialDeleteResponse,
)
from mobilerun_sdk.types.credentials.packages.credentials.field_create_response import (
    Data as CreatedFieldCredential,
)
from mobilerun_sdk.types.credentials.packages.credentials.field_delete_response import (
    FieldDeleteResponse,
)
from mobilerun_sdk.types.credentials.packages.credentials.field_update_response import (
    Data as UpdatedFieldCredential,
)

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.errors import CloudAPIError
from mobilerun.errors.base import InvalidParameter
from mobilerun.models.credentials import (
    VaultEntry,
    VaultField,
    VaultLink,
    VaultWriteResult,
)
from mobilerun.utils.validation import validate_id

FieldType = Literal[
    "email",
    "username",
    "password",
    "api_token",
    "phone_number",
    "two_factor_secret",
    "backup_codes",
    "cc_number",
    "cc_exp",
    "cc_csc",
    "cc_name",
]


class Vault(CloudResource):
    """Operate on the credential vault of one cloud account."""

    @staticmethod
    @contextmanager
    def _secret_write() -> Iterator[None]:
        try:
            yield
        except CloudAPIError as error:
            # The shared boundary mapped the error; its raw SDK cause can echo values.
            error.__cause__ = error.__context__ = None
            raise

    async def list(self) -> list[VaultEntry]:
        """List all credential pages."""
        async with self._request("Vault.list") as sdk:
            items: list[VaultEntry] = []
            page = 1
            while True:
                response = await sdk.credentials.list(page=page)
                items.extend(self._entry(item) for item in response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def list_package(self, package: str) -> builtins.list[VaultEntry]:
        """List credentials in one package."""
        validate_id(package, "package")
        async with self._request("Vault.list_package") as sdk:
            response = await sdk.credentials.packages.list(package)
            return self._package_entries(package, response.data)

    @classmethod
    def _package_entries(
        cls, package: str, rows: builtins.list[PackageCredential]
    ) -> builtins.list[VaultEntry]:
        # A package response may use its storage slug rather than its app ID.
        allowed = {package, package.replace(".", "-")}
        return [cls._entry(item) for item in rows if item.package_name in allowed]

    async def create_package(self, package: str) -> PackageCreateResponse:
        """Create a vault package."""
        validate_id(package, "package")
        async with self._request("Vault.create_package") as sdk:
            return await sdk.credentials.packages.create(package_name=package)

    async def save(
        self,
        package: str,
        name: str,
        fields: Mapping[str, str | Secret],
    ) -> VaultWriteResult:
        """Save a credential in an existing package."""
        self.validate_fields(package, name, fields)
        with self._secret_write():
            async with self._request("Vault.save") as sdk:
                response = await sdk.credentials.packages.credentials.create(
                    package,
                    credential_name=name,
                    fields=[
                        {
                            "field_type": cast(FieldType, key),
                            "value": self._wire_value(value),
                        }
                        for key, value in fields.items()
                    ],
                )
                return VaultWriteResult(
                    self._entry(response.data), response.message, response.success
                )

    @staticmethod
    def _wire_value(value: str | Secret) -> str:
        return value.reveal() if isinstance(value, Secret) else value

    @staticmethod
    def validate_fields(
        package: str, name: str, fields: Mapping[str, str | Secret]
    ) -> None:
        """Check a complete credential before starting a multi-request write."""
        validate_id(package, "package")
        validate_id(name, "name")
        if not isinstance(fields, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, (str, Secret))
            for key, value in fields.items()
        ):
            raise InvalidParameter("fields", "use string field names and values")

    async def create_field(
        self,
        package: str,
        name: str,
        field: str,
        value: str | Secret,
    ) -> VaultWriteResult:
        """Add a credential field."""
        self.validate_field(package, name, field, value)
        with self._secret_write():
            async with self._request("Vault.create_field") as sdk:
                response = await sdk.credentials.packages.credentials.fields.create(
                    name,
                    package_name=package,
                    field_type=cast(FieldType, field),
                    value=self._wire_value(value),
                )
                return VaultWriteResult(
                    self._entry(response.data), response.message, response.success
                )

    async def update(
        self,
        package: str,
        name: str,
        field: str,
        value: str | Secret,
    ) -> VaultWriteResult:
        """Update a credential field."""
        self.validate_field(package, name, field, value)
        with self._secret_write():
            async with self._request("Vault.update") as sdk:
                response = await sdk.credentials.packages.credentials.fields.update(
                    cast(FieldType, field),
                    package_name=package,
                    credential_name=name,
                    value=self._wire_value(value),
                )
                return VaultWriteResult(
                    self._entry(response.data), response.message, response.success
                )

    @staticmethod
    def _entry(
        item: (
            ListedCredential
            | PackageCredential
            | CreatedCredential
            | CreatedFieldCredential
            | UpdatedFieldCredential
        ),
    ) -> VaultEntry:
        link = getattr(item, "link", None)
        return VaultEntry(
            package_name=item.package_name,
            credential_name=item.credential_name,
            fields=[
                VaultField(field.field_type, Secret(field.value) if field.value else "")
                for field in item.fields
            ],
            source=getattr(item, "source", None),
            link=VaultLink(getattr(link, "provider", None)) if link else None,
        )

    async def delete(self, package: str, name: str) -> CredentialDeleteResponse:
        """Delete a credential."""
        validate_id(package, "package")
        validate_id(name, "name")
        async with self._request("Vault.delete") as sdk:
            return await sdk.credentials.packages.credentials.delete(
                name, package_name=package
            )

    async def delete_field(
        self,
        package: str,
        name: str,
        field: str,
    ) -> FieldDeleteResponse:
        """Delete one credential field."""
        self.validate_field(package, name, field, "")
        async with self._request("Vault.delete_field") as sdk:
            return await sdk.credentials.packages.credentials.fields.delete(
                cast(FieldType, field), package_name=package, credential_name=name
            )

    @staticmethod
    def validate_field(
        package: str, name: str, field: str, value: str | Secret
    ) -> None:
        """Check a single field before opening a request."""
        validate_id(package, "package")
        validate_id(name, "name")
        if not isinstance(field, str):
            raise InvalidParameter("field", "use a string")
        if not isinstance(value, (str, Secret)):
            raise InvalidParameter("value", "use a string")
