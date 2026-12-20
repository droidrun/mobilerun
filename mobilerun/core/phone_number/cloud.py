"""Compatibility exports for phone number extensions and host actions."""

from .legacy.base import PhoneNumber
from .legacy.cloud import CloudPhoneNumber
from .telephony import attach, detach, send, wait_ready

__all__ = ["PhoneNumber", "CloudPhoneNumber", "attach", "detach", "send", "wait_ready"]
