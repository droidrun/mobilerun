"""Compatibility imports for 1.x file credentials."""

from mobilerun.core.credentials.legacy.dict import DictCredentials
from mobilerun.core.credentials.legacy.file import FileCredentials
from mobilerun.core.credentials.store import LocalCredentialStore
from mobilerun.models.credentials import Credential

__all__ = ["DictCredentials", "FileCredentials", "LocalCredentialStore", "Credential"]
