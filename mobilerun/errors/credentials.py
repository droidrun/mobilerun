"""Credential lookup, storage, and policy errors."""

from mobilerun.errors.base import CredentialError


class CredentialNotFoundError(CredentialError, KeyError):
    """Raised when a credential key is not found."""

    __str__ = Exception.__str__


class CredentialFieldNotFound(CredentialNotFoundError):
    """Raised when a requested credential field cannot be found."""


class CredentialDeviceRequired(CredentialError):
    """Protected typing requires an explicit device on the credential provider."""


class CredentialReadError(CredentialError):
    """A credential file cannot be read."""


class CredentialFormatError(CredentialError, ValueError):
    """A credential file is malformed."""
