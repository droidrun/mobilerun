"""Credential lookup, storage, and policy errors."""

from mobilerun.errors.base import CredentialError


class CredentialReadError(CredentialError):
    """A credential file cannot be read."""


class CredentialFormatError(CredentialError, ValueError):
    """A credential file is malformed."""
