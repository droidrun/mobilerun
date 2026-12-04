"""Read and send messages using a phone number."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from mobilerun.models.billing import Billing

if TYPE_CHECKING:
    from mobilerun_sdk.types.numbers import MessageSendResponse
    from mobilerun_sdk.types.numbers.message_list_response import Item as MessageItem


class PhoneNumber(Protocol):
    """Phone number identity and messaging without resource lifecycle operations."""

    @property
    def id(self) -> str: ...

    @property
    def phone_number(self) -> str | None: ...

    @property
    def device_id(self) -> str | None: ...

    async def messages(self, *, after: datetime | None = None) -> list[MessageItem]: ...

    async def send(
        self, to: str, text: str, *, billing: Billing | str | None = None
    ) -> MessageSendResponse: ...

    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str: ...
