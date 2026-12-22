"""Value-safe credential data and host-owned policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Self, TypeAlias

from pydantic import SecretStr
from typing_extensions import NotRequired, TypedDict

from mobilerun.errors.credentials import CredentialFormatError

if TYPE_CHECKING:
    from mobilerun_core import Secret


FieldType: TypeAlias = Literal[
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


class SavedLogin(TypedDict, total=False):
    """Saved cloud login with wrapped authentication values."""

    api_key: SecretStr
    access_token: SecretStr
    auth_url: str
    auth_type: str
    saved_at: str


class CredentialMetadata(TypedDict):
    """Public metadata with optional vault-provider provenance."""

    package: str | None
    name: str
    fields: list[str]
    source: NotRequired[str]


@dataclass(frozen=True)
class VaultField:
    field_type: str
    value: Secret | str  # Core Secret rejects empty strings; only "" remains unwrapped.


@dataclass(frozen=True)
class VaultLink:
    provider: str | None


@dataclass(frozen=True)
class VaultEntry:
    package_name: str
    credential_name: str
    fields: list[VaultField]
    source: str | None = None
    link: VaultLink | None = None

    def metadata(self, *, package: str | None = None) -> CredentialMetadata:
        """Expose names of populated fields, never their values."""
        result: CredentialMetadata = {
            "package": self.package_name if package is None else package,
            "name": self.credential_name,
            "fields": list(
                dict.fromkeys(
                    entry.field_type for entry in self.fields if entry.value != ""
                )
            ),
        }
        if self.source == "onepassword" or (
            self.link is not None and self.link.provider == "onepassword"
        ):
            result["source"] = "1password"
        return result


@dataclass(frozen=True)
class VaultWriteResult:
    data: VaultEntry
    message: str
    success: bool


@dataclass(init=False)
class Credential:
    package: str | None
    name: str
    fields: dict[str, Secret]

    def __init__(
        self, package: str | None, name: str, fields: Mapping[str, str | Secret]
    ) -> None:
        from mobilerun_core import Secret

        self.package = package
        self.name = name
        self.fields = {
            key: value if isinstance(value, Secret) else Secret(value)
            for key, value in fields.items()
            if value != ""
        }

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, object] | Mapping[str | None, object]
    ) -> list[Self]:
        """Convert flat names or package → name → fields into records."""
        from mobilerun_core import Secret

        result: list[Self] = []
        for key, value in mapping.items():
            if isinstance(value, (str, Secret)) and isinstance(key, str):
                result.append(cls(None, key, {"password": value}))
            elif isinstance(value, dict):
                for name, fields in value.items():
                    if (
                        not isinstance(name, str)
                        or not isinstance(fields, dict)
                        or not all(
                            isinstance(v, (str, Secret)) for v in fields.values()
                        )
                    ):
                        raise CredentialFormatError(
                            "Credential fields must map field types to strings"
                        )
                    result.append(cls(key, name, fields))
            else:
                raise CredentialFormatError(
                    "Credentials must be strings or package mappings"
                )
        return result
