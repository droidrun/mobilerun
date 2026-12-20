"""Framework 1.x compatibility import for CloudFixedProxy."""

from .legacy.base import Proxy
from .legacy.cloud_fixed import CloudFixedProxy

__all__ = ["Proxy", "CloudFixedProxy"]
