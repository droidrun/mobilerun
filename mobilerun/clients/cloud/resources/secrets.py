"""Bound vault SDK operations; package and cache policy belongs to core."""

import builtins
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Literal, cast, get_args, get_type_hints

from mobilerun_sdk.types.credential_list_response import Item
from mobilerun_sdk.types.credentials.package_create_response import (
    PackageCreateResponse,
)
from mobilerun_sdk.types.credentials.package_list_response import Data
from mobilerun_sdk.types.credentials.packages.credential_create_params import Field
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
from pydantic import SecretStr

from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.errors import CloudAPIError
from mobilerun.errors.base import InvalidParameter
from mobilerun.utils.network.quiet import quiet_transport_logs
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
FIELD_TYPES = frozenset(get_args(get_type_hints(Field)["field_type"]))


class Vault(CloudResource):
    """Operate on the credential vault of one cloud account."""

    @staticmethod
    @contextmanager
    def _secret_write() -> Iterator[None]:
        with quiet_transport_logs("mobilerun_sdk._base_client"):
            try:
                yield
            except CloudAPIError as error:
                # The shared boundary mapped the error; its raw SDK cause can echo values.
                error.__cause__ = error.__context__ = None
                raise

    async def list(self) -> list[Item]:
        """List all credential pages."""
        async with self._request("Vault.list") as sdk:
            items, page = [], 1
            while True:
                response = await sdk.credentials.list(page=page)
                items.extend(response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def list_package(self, package: str) -> builtins.list[Data]:
        """List credentials in one package."""
        validate_id(package, "package")
        async with self._request("Vault.list_package") as sdk:
            return (await sdk.credentials.packages.list(package)).data

    async def create_package(self, package: str) -> PackageCreateResponse:
        """Create a vault package."""
        validate_id(package, "package")
        async with self._request("Vault.create_package") as sdk:
            return await sdk.credentials.packages.create(package_name=package)

    async def save(
        self,
        package: str,
        name: str,
        fields: Mapping[str, str | SecretStr],
    ) -> CredentialCreateResponse:
        """Save a credential in an existing package."""
        self.validate_fields(package, name, fields)
        with self._secret_write():
            async with self._request("Vault.save") as sdk:
                return await sdk.credentials.packages.credentials.create(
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

    @staticmethod
    def _wire_value(value: str | SecretStr) -> str:
        return value.get_secret_value() if isinstance(value, SecretStr) else value

    @staticmethod
    def validate_fields(
        package: str, name: str, fields: Mapping[str, str | SecretStr]
    ) -> None:
        """Check a complete credential before starting a multi-request write."""
        validate_id(package, "package")
        validate_id(name, "name")
        if not isinstance(fields, Mapping) or any(
            not isinstance(key, str)
            or key not in FIELD_TYPES
            or not isinstance(value, (str, SecretStr))
            for key, value in fields.items()
        ):
            raise InvalidParameter(
                "fields", "use supported field types and string values"
            )

    async def create_field(
        self,
        package: str,
        name: str,
        field: str,
        value: str | SecretStr,
    ) -> FieldCreateResponse:
        """Add a credential field."""
        self.validate_field(package, name, field, value)
        with self._secret_write():
            async with self._request("Vault.create_field") as sdk:
                return await sdk.credentials.packages.credentials.fields.create(
                    name,
                    package_name=package,
                    field_type=cast(FieldType, field),
                    value=self._wire_value(value),
                )

    async def update(
        self,
        package: str,
        name: str,
        field: str,
        value: str | SecretStr,
    ) -> FieldUpdateResponse:
        """Update a credential field."""
        self.validate_field(package, name, field, value)
        with self._secret_write():
            async with self._request("Vault.update") as sdk:
                return await sdk.credentials.packages.credentials.fields.update(
                    cast(FieldType, field),
                    package_name=package,
                    credential_name=name,
                    value=self._wire_value(value),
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
        package: str, name: str, field: str, value: str | SecretStr
    ) -> None:
        """Check a single field before opening a request."""
        validate_id(package, "package")
        validate_id(name, "name")
        if not isinstance(field, str) or field not in FIELD_TYPES:
            raise InvalidParameter("field", "use a supported field type")
        if not isinstance(value, (str, SecretStr)):
            raise InvalidParameter("value", "use a string")
