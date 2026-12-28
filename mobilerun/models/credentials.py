"""Value-safe credential data and host-owned policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import SecretStr
from typing_extensions import NotRequired, TypedDict

if TYPE_CHECKING:
    from mobilerun_core import Secret


class SavedLogin(TypedDict, total=False):
    """Saved cloud login with wrapped authentication values."""

    api_key: SecretStr
    access_token: SecretStr
    auth_url: str
    auth_type: str
    saved_at: str
    expires_at: str
    scope: str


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


@dataclass(frozen=True)
class VaultWriteResult:
    data: VaultEntry
    message: str
    success: bool
