"""Errors raised when resolving installed operator plugins."""

from mobilerun.errors.base import OperatorError


class OperatorPluginError(OperatorError):
    """An operator entry point is missing, broken, or invalid."""
