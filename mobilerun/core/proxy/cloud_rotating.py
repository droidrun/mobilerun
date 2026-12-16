"""Use an existing rotating residential Connect proxy."""

from mobilerun.core.proxy.cloud_fixed import CloudFixedProxy


class CloudRotatingProxy(CloudFixedProxy):
    """A single existing rotating residential Connect proxy."""
