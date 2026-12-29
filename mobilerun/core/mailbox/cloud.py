"""Framework 1.x compatibility import for CloudMailbox."""

from .legacy.base import Mailbox
from .legacy.cloud import CloudMailbox

__all__ = ["Mailbox", "CloudMailbox"]
