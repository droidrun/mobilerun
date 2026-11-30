"""Value-safe credential data and host-owned policies."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

from typing_extensions import NotRequired, TypedDict

from mobilerun.errors.credentials import CredentialFormatError


class CredentialMetadata(TypedDict):
    """Public metadata with optional vault-provider provenance."""

    package: str | None
    name: str
    fields: list[str]
    source: NotRequired[str]


@dataclass
class Credential:
    package: str | None
    name: str
    fields: dict[str, str] = field(repr=False)

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, object] | Mapping[str | None, object]
    ) -> list[Self]:
        """Convert flat names or package → name → fields into records."""
        result: list[Self] = []
        for key, value in mapping.items():
            if isinstance(value, str) and isinstance(key, str):
                result.append(cls(None, key, {"password": value}))
            elif isinstance(value, dict):
                for name, fields in value.items():
                    if (
                        not isinstance(name, str)
                        or not isinstance(fields, dict)
                        or not all(isinstance(v, str) for v in fields.values())
                    ):
                        raise CredentialFormatError(
                            "Credential fields must map field types to strings"
                        )
                    result.append(cls(key, name, fields.copy()))
            else:
                raise CredentialFormatError(
                    "Credentials must be strings or package mappings"
                )
        return result

    def __repr__(self) -> str:
        return f"Credential(package={self.package!r}, name={self.name!r}, fields={list(self.fields)!r})"


@dataclass(frozen=True)
class CredentialPolicy:
    """Host-owned policy for a named field, optionally limited to one package."""

    name: str
    field: str = "password"
    package: str | None = None
    requires_approval: bool = False
    mask_from_start: bool = False
    mask_card_numbers: bool = False

    def matches(self, package: str | None, field: str, name: str | None) -> bool:
        # A partial selector must not bypass a protected field it could match.
        return (
            (name is None or self.name == name)
            and self.field == field
            and (package is None or self.package is None or self.package == package)
        )
