"""File-backed vault extension."""

from pathlib import Path
from typing import Any

from mobilerun_core import Device

from mobilerun.core.credentials.legacy.dict import DictCredentials
from mobilerun.core.credentials.store import LocalCredentialStore
from mobilerun.models.credentials import Credential


class FileCredentials(DictCredentials, LocalCredentialStore):
    """Private file snapshot refreshed after each successful atomic edit."""

    def __init__(
        self, path: str | Path, *, device: Device | None = None, name: str | None = None
    ) -> None:
        LocalCredentialStore.__init__(self, path)
        super().__init__(self._read(), device=device, name=name)

    def _write(self, data: dict[str | None, Any]) -> None:
        snapshot = Credential.from_mapping(data)
        super()._write(data)
        self._credentials = snapshot
