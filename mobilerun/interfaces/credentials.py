"""Read credential metadata and type stored secrets."""

import builtins
from typing import Protocol

from mobilerun.models import CredentialMetadata


class Credentials(Protocol):
    """Credential access without exposing stored secret values."""

    async def list(
        self, package: str | None = None
    ) -> builtins.list[CredentialMetadata]: ...

    async def type_secret(
        self, name: str, *, package: str | None = None, field: str | None = None
    ) -> None: ...

    def requires_approval(
        self, package: str | None, field: str, name: str | None
    ) -> bool: ...
