"""Value-safe credential data and host-owned policies."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from pydantic import SecretStr
from typing_extensions import NotRequired, TypedDict

from mobilerun.errors.credentials import CredentialFormatError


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


@dataclass(init=False)
class Credential:
    package: str | None
    name: str
    fields: dict[str, SecretStr]

    def __init__(
        self, package: str | None, name: str, fields: Mapping[str, str | SecretStr]
    ) -> None:
        self.package = package
        self.name = name
        self.fields = {
            key: value if isinstance(value, SecretStr) else SecretStr(value)
            for key, value in fields.items()
        }

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, object] | Mapping[str | None, object]
    ) -> list[Self]:
        """Convert flat names or package → name → fields into records."""
        result: list[Self] = []
        for key, value in mapping.items():
            if isinstance(value, (str, SecretStr)) and isinstance(key, str):
                result.append(cls(None, key, {"password": value}))
            elif isinstance(value, dict):
                for name, fields in value.items():
                    if (
                        not isinstance(name, str)
                        or not isinstance(fields, dict)
                        or not all(
                            isinstance(v, (str, SecretStr)) for v in fields.values()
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
