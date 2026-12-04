"""Framework implementation base for phone-number extensions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from types import TracebackType
from typing import TYPE_CHECKING

from mobilerun.core.extensions import Extension
from mobilerun.models.billing import Billing
from mobilerun.models.context import ContextItem

if TYPE_CHECKING:
    from mobilerun_sdk.types.numbers import MessageSendResponse
    from mobilerun_sdk.types.numbers.message_list_response import Item as MessageItem


class PhoneNumber(Extension, ABC):
    """Subclass to implement the ``mobilerun.interfaces.PhoneNumber`` contract."""

    default_name = "sms"

    @property
    @abstractmethod
    def id(self) -> str: ...

    @property
    @abstractmethod
    def phone_number(self) -> str | None: ...

    @property
    @abstractmethod
    def device_id(self) -> str | None: ...

    @abstractmethod
    async def messages(self, *, after: datetime | None = None) -> list[MessageItem]: ...

    @abstractmethod
    async def send(
        self, to: str, text: str, *, billing: Billing | str | None = None
    ) -> MessageSendResponse: ...

    @abstractmethod
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str: ...

    async def context(self) -> tuple[ContextItem, ...]:
        return (ContextItem(self.name, "phone_number", {"number": self.phone_number}),)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
