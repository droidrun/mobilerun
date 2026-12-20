"""Framework 1.x compatibility import for CloudRotatingProxy."""

from .legacy.cloud_fixed import CloudFixedProxy
from .legacy.cloud_rotating import CloudRotatingProxy

__all__ = ["CloudFixedProxy", "CloudRotatingProxy"]
