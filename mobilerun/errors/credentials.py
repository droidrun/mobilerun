"""Errors for local credential files."""

from mobilerun.errors.base import CredentialError


class CredentialReadError(CredentialError):
    """A credential file cannot be read."""


class CredentialFormatError(CredentialError, ValueError):
    """A credential file is malformed."""


class LocalCredentialMissing(CredentialError, ValueError):
    """A local credential or field does not exist."""

    def __init__(
        self, package: str | None, name: str, field: str | None = None
    ) -> None:
        scope = (
            f"in package {package!r}" if package is not None else "without a package"
        )
        if field is None:
            super().__init__(f"Credential {name!r} {scope} was not found.")
        else:
            super().__init__(
                f"Field {field!r} was not found in credential {name!r} {scope}."
            )


class LocalCredentialConflict(CredentialError, ValueError):
    """A package name conflicts with a flat credential."""
