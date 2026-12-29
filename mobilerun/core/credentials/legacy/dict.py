"""In-memory credentials using the shared mapping normalizer."""

from collections.abc import Mapping

from mobilerun_core import Device

from mobilerun.core.credentials.legacy.base import CredentialProvider
from mobilerun.models.credentials import Credential


class DictCredentials(CredentialProvider):
    def __init__(
        self,
        mapping: Mapping[str, object] | Mapping[str | None, object],
        *,
        device: Device | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(device=device, name=name)
        self._credentials = Credential.from_mapping(mapping)
