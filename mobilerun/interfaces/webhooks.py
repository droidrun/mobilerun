"""Register and manage webhook endpoints."""

import builtins
from collections.abc import Sequence
from typing import Protocol

from mobilerun.models import WebhookEndpoint


class Webhooks(Protocol):
    """Account webhook endpoint operations."""

    async def register(
        self,
        url: str,
        *,
        event_types: Sequence[str],
        idempotency_key: str | None = None,
    ) -> WebhookEndpoint: ...

    async def get(self, endpoint_id: str) -> WebhookEndpoint: ...

    async def list(self) -> builtins.list[WebhookEndpoint]: ...

    async def ping(self, endpoint_id: str) -> tuple[bool, int | None]: ...

    async def find_by_url(self, url: str) -> WebhookEndpoint | None: ...

    async def delete(self, endpoint_id: str) -> None: ...
