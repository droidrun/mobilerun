"""Compatibility imports for 1.x base credentials."""

from mobilerun.core.credentials.legacy.base import CredentialProvider
from mobilerun.errors.credentials import CredentialDeviceRequired
from mobilerun.models.credentials import Credential

__all__ = ["CredentialProvider", "CredentialDeviceRequired", "Credential"]
