"""Informational included mailbox capacity."""

from mobilerun_core import AsyncMobilerun


async def included_available(run: AsyncMobilerun) -> int | None:
    """Return remaining included capacity; None means unlimited."""
    data = (await run.client.mailboxes.capacity()).data
    return 0 if data.status == "not_included" else data.remaining
