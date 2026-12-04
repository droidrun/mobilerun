"""Framework implementation base for mailbox extensions."""

from abc import ABC, abstractmethod
from datetime import datetime
from types import TracebackType

from mobilerun.core.extensions import Extension
from mobilerun.models.context import ContextItem


class Mailbox(Extension, ABC):
    """Subclass to implement the ``mobilerun.interfaces.Mailbox`` contract."""

    default_name = "email"

    @property
    @abstractmethod
    def address(self) -> str | None: ...

    @abstractmethod
    async def wait_for_code(
        self,
        *,
        sender: str | None = None,
        timeout: float = 60,
        after: datetime | None = None,
    ) -> str: ...

    async def context(self) -> tuple[ContextItem, ...]:
        return (ContextItem(self.name, "mailbox", {"address": self.address}),)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
