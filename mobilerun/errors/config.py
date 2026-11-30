"""Configuration-file errors."""

from .base import ConfigError


class OutdatedConfigError(ConfigError):
    """Raised when user config is unreadable or invalid."""
