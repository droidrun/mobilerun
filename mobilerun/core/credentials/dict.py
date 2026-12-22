"""In-memory credentials using the shared mapping normalizer."""

from collections.abc import Mapping

from mobilerun_core import Secret
from mobilerun_core.models.credentials import CredentialEntry
from mobilerun_core.resources.credentials import ANY_PACKAGE, AnyPackage, Credentials

from mobilerun.models.credentials import Credential


class DictCredentials(Credentials):
    def __init__(
        self,
        mapping: Mapping[str, object] | Mapping[str | None, object],
    ) -> None:
        super().__init__()
        self._credentials = Credential.from_mapping(mapping)

    @property
    def id(self) -> None:
        return None

    @property
    def credential_names(self) -> tuple[str, ...]:
        """Return credential names in storage order, without values."""
        return tuple(item.name for item in self._credentials)

    @property
    def entries(self) -> tuple[CredentialEntry, ...]:
        """Return credential names and field names, never values."""
        return tuple(
            CredentialEntry(
                item.name, tuple(item.fields), None, package_name=item.package
            )
            for item in self._credentials
        )

    async def lookup(
        self,
        credential_name: str,
        *,
        field: str | None = None,
        package_name: str | None | AnyPackage = ANY_PACKAGE,
    ) -> Secret:
        self._ensure_open()
        matches = [
            item
            for item in self._credentials
            if item.name == credential_name
            and (package_name is ANY_PACKAGE or item.package == package_name)
            and (field is None or field in item.fields)
        ]
        if len(matches) != 1:
            raise ValueError("Credential not found or ambiguous")
        fields = matches[0].fields
        if field is None:
            if "password" in fields:
                field = "password"
            elif len(fields) == 1:
                field = next(iter(fields))
            else:
                raise ValueError("Credential field not found or ambiguous")
        return fields[field]
