"""Framework implementation base for phone-number extensions."""

from abc import ABC, abstractmethod
from datetime import datetime

from mobilerun.core.extensions import Extension
from mobilerun.models import SmsMessage


class PhoneNumber(Extension, ABC):
    """Base extension for sending and receiving SMS messages."""

    default_name = "sms"

    @property
    @abstractmethod
    def phone_number(self) -> str | None: ...

    @abstractmethod
    async def messages(self, *, after: datetime | None = None) -> list[SmsMessage]: ...

    @abstractmethod
    async def send(self, to: str, text: str) -> SmsMessage: ...

    @abstractmethod
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str: ...
