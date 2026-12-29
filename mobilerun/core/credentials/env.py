"""Compatibility imports for 1.x env credentials."""

from mobilerun.core.credentials.legacy.dict import DictCredentials
from mobilerun.core.credentials.legacy.env import EnvCredentials

__all__ = ["DictCredentials", "EnvCredentials"]
