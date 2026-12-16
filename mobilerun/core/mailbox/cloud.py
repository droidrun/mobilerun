"""A resource-bound cloud mailbox extension."""

import asyncio
from collections.abc import Generator
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Self

from mobilerun.clients.cloud.resources.mailboxes import Mailboxes, MessageItem
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.extensions import function
from mobilerun.core.mailbox.base import Mailbox
from mobilerun.errors import ExtensionClosed
from mobilerun.models.context import ContextItem
from mobilerun.utils.codes import wait_for_code
from mobilerun.utils.timestamps import to_api_timestamp


class CloudMailbox(Mailbox):
    """Read messages from one existing mailbox; closing never deletes it."""

    is_cloud = True

    def __init__(
        self,
        mailbox_id: str,
        *,
        client: AsyncMobilerun | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        if not isinstance(mailbox_id, str) or not mailbox_id.strip():
            raise ValueError("Resource id must not be empty")
        self._id = mailbox_id
        self._mailboxes = Mailboxes(client=client)
        self._address: str | None = None
        self._lock = asyncio.Lock()
        self._resource_closed = False

    @classmethod
    def _from_ready(
        cls,
        mailbox_id: str,
        address: str,
        *,
        client: AsyncMobilerun | None,
        name: str | None,
    ) -> Self:
        mailbox = cls(mailbox_id, client=client, name=name)
        mailbox._address = address
        return mailbox

    @property
    def id(self) -> str:
        return self._id

    @property
    def address(self) -> str | None:
        return self._address

    def __await__(self) -> Generator[Any, None, Self]:
        return self._ready().__await__()

    async def _ready(self) -> Self:
        async with self._lock:
            self._ensure_open()
            if self._address is None:
                self._address = (await self._mailboxes.retrieve(self.id)).data.address
        return self

    async def __aenter__(self) -> Self:
        return await self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def context(self) -> tuple[ContextItem, ...]:
        return (ContextItem(self.name, "mailbox", {"address": self.address}),)

    @function
    async def messages(self) -> list[MessageItem]:
        """List email message history for this mailbox."""
        async with self._lock:
            self._ensure_open()
            return await self._mailboxes.messages(self.id)

    @function
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str:
        """Wait for a verification code sent to this mailbox."""
        since = to_api_timestamp(after or datetime.now(timezone.utc))

        async def fetch(sender: str | None) -> str | None:
            response = await self._mailboxes.otp(
                self.id,
                after=since,
                min_length=4,
                max_length=8,
                **({"sender": sender} if sender is not None else {}),
            )
            return response.data.code if response and response.data else None

        async with self._lock:
            self._ensure_open()
            return await wait_for_code(fetch, timeout=timeout, sender=sender)

    def _ensure_open(self) -> None:
        if self._resource_closed:
            raise ExtensionClosed("Mailbox is closed")

    async def on_close(self) -> None:
        async with self._lock:
            self._resource_closed = True
