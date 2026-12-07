"""Provider-independent SMS message data."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


@dataclass(frozen=True)
class SmsMessage:
    """An SMS message; its body may contain a verification code."""

    id: str
    direction: Literal["inbound", "outbound"]
    status: str
    occurred_at: datetime
    body: str | None = field(default=None, repr=False)
    peer_number: str | None = field(default=None, repr=False)
    detected_sender: str | None = None
