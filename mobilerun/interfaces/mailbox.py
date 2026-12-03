"""Read verification codes from a mailbox."""

from datetime import datetime
from typing import Protocol


class Mailbox(Protocol):
    """Mailbox access. The address is None until it has been resolved."""

    @property
    def address(self) -> str | None: ...

    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str: ...
