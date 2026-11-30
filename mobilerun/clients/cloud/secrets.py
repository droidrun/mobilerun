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

from mobilerun.clients.cloud.resource import CloudResource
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

    async def list(self) -> list[Item]:
        """List all credential pages."""
        async with self._request("List vault credentials", Billing.NO_COMMERCE) as sdk:
            items, page = [], 1
            while True:
                response = await sdk.credentials.list(page=page)
                items.extend(response.items)
                if not response.pagination.has_next:
                    return items
                page += 1

    async def list_package(self, package: str) -> builtins.list[Data]:
        """List credentials in one package."""
        async with self._request("List vault package", Billing.NO_COMMERCE) as sdk:
            return (await sdk.credentials.packages.list(package)).data

    async def create_package(self, package: str) -> PackageCreateResponse:
        """Create a vault package."""
        async with self._request("Create vault package", Billing.NO_COMMERCE) as sdk:
            return await sdk.credentials.packages.create(package_name=package)

    async def save(
        self, package: str, name: str, fields: dict[FieldType, str]
    ) -> CredentialCreateResponse:
        """Save a credential in an existing package."""
        with self._secret_write(*fields.values()):
            async with self._request(
                "Save vault credential", Billing.NO_COMMERCE
            ) as sdk:
                return await sdk.credentials.packages.credentials.create(
                    package,
                    credential_name=name,
                    fields=[
                        {"field_type": key, "value": value}
                        for key, value in fields.items()
                    ],
                )

    async def create_field(
        self, package: str, name: str, field: FieldType, value: str
    ) -> FieldCreateResponse:
        """Add a credential field."""
        with self._secret_write(value):
            async with self._request("Create vault field", Billing.NO_COMMERCE) as sdk:
                return await sdk.credentials.packages.credentials.fields.create(
                    name, package_name=package, field_type=field, value=value
                )

    async def update(
        self, package: str, name: str, field: FieldType, value: str
    ) -> FieldUpdateResponse:
        """Update a credential field."""
        with self._secret_write(value):
            async with self._request("Update vault field", Billing.NO_COMMERCE) as sdk:
                return await sdk.credentials.packages.credentials.fields.update(
                    field, package_name=package, credential_name=name, value=value
                )

    async def delete(self, package: str, name: str) -> CredentialDeleteResponse:
        """Delete a credential."""
        async with self._request("Delete vault credential", Billing.NO_COMMERCE) as sdk:
            return await sdk.credentials.packages.credentials.delete(
                name, package_name=package
            )

    async def delete_field(
        self, package: str, name: str, field: FieldType
    ) -> FieldDeleteResponse:
        """Delete one credential field."""
        async with self._request("Delete vault credential", Billing.NO_COMMERCE) as sdk:
            return await sdk.credentials.packages.credentials.fields.delete(
                field, package_name=package, credential_name=name
            )
