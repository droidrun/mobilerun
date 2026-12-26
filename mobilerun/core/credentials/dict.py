"""Compatibility imports for 1.x dict credentials."""

from mobilerun.core.credentials.legacy.base import CredentialProvider
from mobilerun.core.credentials.legacy.dict import DictCredentials
from mobilerun.models.credentials import Credential

__all__ = ["CredentialProvider", "DictCredentials", "Credential"]
