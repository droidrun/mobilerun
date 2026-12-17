"""Public mailbox account metadata."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MailboxProduct:
    """A mailbox account entry without checkout information."""

    id: str
    address: str | None
    status: str
