"""Errors shared by plugin loaders and their callers."""

from mobilerun.errors.base import MobilerunError


class PluginAPIVersionError(MobilerunError):
    """An add-on did not declare the supported plugin API version."""
