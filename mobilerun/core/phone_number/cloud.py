"""Compatibility exports for phone number extensions and host actions."""

from .legacy.base import PhoneNumber
from .legacy.cloud import CloudPhoneNumber
from .telephony import send, wait_ready

__all__ = ["PhoneNumber", "CloudPhoneNumber", "send", "wait_ready"]
