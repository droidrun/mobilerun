"""Compatibility imports for 1.x cloud credentials."""

from mobilerun.core.credentials.legacy.cloud import CloudCredentials
from mobilerun.core.credentials.legacy.dict import DictCredentials
from mobilerun.models.credentials import Credential

__all__ = ["DictCredentials", "CloudCredentials", "Credential"]
