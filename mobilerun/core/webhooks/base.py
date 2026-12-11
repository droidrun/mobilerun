"""Register and manage webhook endpoints."""

import builtins
from abc import ABC, abstractmethod
from collections.abc import Sequence

from mobilerun.models import WebhookEndpoint
from mobilerun.models.webhooks import WebhookRegistration


class Webhooks(ABC):
    """Account webhook endpoint operations."""

    @abstractmethod
    async def register(
        self,
        url: str,
        *,
        event_types: Sequence[str],
        idempotency_key: str | None = None,
    ) -> WebhookRegistration: ...

    @abstractmethod
    async def get(self, endpoint_id: str) -> WebhookEndpoint: ...

    @abstractmethod
    async def list(self) -> builtins.list[WebhookEndpoint]: ...

    @abstractmethod
    async def ping(self, endpoint_id: str) -> tuple[bool, int | None]: ...

    @abstractmethod
    async def find_by_url(self, url: str) -> WebhookEndpoint | None: ...

    @abstractmethod
    async def delete(self, endpoint_id: str) -> None: ...
