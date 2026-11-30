"""Credential extensions with optional protected input on a core device."""

from mobilerun.core.credentials.base import CredentialProvider
from mobilerun.core.credentials.cloud import CloudCredentials
from mobilerun.core.credentials.dict import DictCredentials
from mobilerun.core.credentials.env import EnvCredentials
from mobilerun.core.credentials.file import FileCredentials
from mobilerun.errors.credentials import CredentialDeviceRequired
from mobilerun.models.credentials import Credential, CredentialPolicy

__all__ = [
    "Credential",
    "CredentialDeviceRequired",
    "CredentialPolicy",
    "CredentialProvider",
    "DictCredentials",
    "FileCredentials",
    "EnvCredentials",
    "CloudCredentials",
]
