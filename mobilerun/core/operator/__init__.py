"""Device operator interface."""

from .base import Operator
from .helpers.plugins import load_operator

__all__ = ["Operator", "load_operator"]
