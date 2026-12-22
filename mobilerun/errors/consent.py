"""Errors raised when user consent is unavailable or declined."""

from mobilerun.errors.base import MobilerunError


class ConsentError(MobilerunError):
    """Consent was declined or unavailable, potentially inside an action."""
