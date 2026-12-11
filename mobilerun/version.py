"""Installed package version."""

from importlib.metadata import version

__version__ = version("mobilerun")

# Contract version for add-ons (CLI plugins, operators, macro handoff).
# Bumped on every breaking change to what an add-on may import or implement.
PLUGIN_API_VERSION = 1
