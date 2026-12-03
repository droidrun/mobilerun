"""Phone number resource interface."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime

from mobilerun.core.extensions import Extension


class PhoneNumber(Extension, ABC):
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
    async def messages(self, *, after: datetime | None = None) -> Sequence[object]: ...

    @abstractmethod
    async def send(self, to: str, text: str) -> object: ...

    @abstractmethod
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str: ...
