"""Manage organization webhook endpoints using the configured cloud account."""

import asyncio
from collections.abc import Sequence
from uuid import UUID

from mobilerun_sdk.types.webhook_create_response import Data as Created
from mobilerun_sdk.types.webhook_list_response import Item
from mobilerun_sdk.types.webhook_retrieve_response import Data as Retrieved

from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.config.settings import get_settings
from mobilerun.errors.base import InvalidParameter
from mobilerun.errors.cloud import CloudTimeout
from mobilerun.models.webhooks import WebhookEndpoint
from mobilerun.utils.network.quiet import quiet_transport_logs
from mobilerun.utils.webhooks.urls import validate_webhook_url

from .base import Webhooks
from .helpers.requests import request_webhook

DEFAULT_WEBHOOK_EVENT = "workflow.step.emit"


class CloudWebhooks(Webhooks):
    """Each operation closes its own client. Finding an endpoint does not transfer ownership."""

    async def register(
        self,
        url: str,
        *,
        event_types: Sequence[str],
        idempotency_key: str | None = None,
    ) -> WebhookEndpoint:
        """Register a destination. An empty filter subscribes to all events."""
        key = "CloudWebhooks.register"
        if (
            not isinstance(event_types, Sequence)
            or isinstance(event_types, (str, bytes))
            or any(not isinstance(event, str) for event in event_types)
        ):
            raise InvalidParameter("event_types", "use a sequence of strings")
        if idempotency_key is not None and not isinstance(idempotency_key, str):
            raise InvalidParameter("idempotency_key", "use a string")
        url = validate_webhook_url(url)
        with quiet_transport_logs("mobilerun_sdk._base_client"):
            async with cloud_client() as client:
                response = await request_webhook(
                    client.webhooks.create(
                        url=url,
                        event_types=list(event_types),
                        idempotency_key=idempotency_key,
                    ),
                    key,
                )
                return self._endpoint(response.data, response.data.secret)

    async def get(self, endpoint_id: str) -> WebhookEndpoint:
        """Get endpoint metadata by UUID."""
        key = "CloudWebhooks.get"
        endpoint_id = self._endpoint_id(endpoint_id)
        async with cloud_client() as client:
            response = await request_webhook(
                client.webhooks.retrieve(endpoint_id),
                key,
            )
            return self._endpoint(response.data)

    async def list(self) -> list[WebhookEndpoint]:
        """List all endpoint kinds and states visible to the account."""
        key = "CloudWebhooks.list"
        page_size = get_settings().MOBILERUN_WEBHOOK_PAGE_SIZE
        endpoints: list[WebhookEndpoint] = []
        async with cloud_client() as client:
            page = 1
            while True:
                response = await request_webhook(
                    client.webhooks.list(page=page, page_size=page_size),
                    key,
                )
                endpoints.extend(self._endpoint(item) for item in response.items)
                if not response.pagination.has_next:
                    return endpoints
                page += 1

    async def ping(self, endpoint_id: str) -> tuple[bool, int | None]:
        """Send one service-signed test. Return success and receiver HTTP status."""
        key = "CloudWebhooks.ping"
        endpoint_id = self._endpoint_id(endpoint_id)
        timeout = get_settings().MOBILERUN_WEBHOOK_PING_TIMEOUT
        async with cloud_client() as client:
            try:
                async with asyncio.timeout(timeout):
                    response = await request_webhook(
                        client.with_options(max_retries=0).webhooks.test_delivery(
                            endpoint_id
                        ),
                        key,
                    )
            except TimeoutError:
                raise CloudTimeout(operation="Ping webhook") from None
        data = response.data
        return data.success, (
            int(data.status_code) if data.status_code is not None else None
        )

    async def find_by_url(self, url: str) -> WebhookEndpoint | None:
        """Find a non-deleted HTTP endpoint by canonical URL, without changing its state."""
        target = validate_webhook_url(url)
        return next(
            (
                e
                for e in await self.list()
                if e.kind == "http"
                and e.url
                and e.state != "DELETED"
                and e.url == target
            ),
            None,
        )

    async def delete(self, endpoint_id: str) -> None:
        """Delete by UUID. Callers must decide whether they own or may delete it."""
        key = "CloudWebhooks.delete"
        endpoint_id = self._endpoint_id(endpoint_id)
        async with cloud_client() as client:
            await request_webhook(
                client.webhooks.delete(endpoint_id),
                key,
            )

    @staticmethod
    def _endpoint(
        data: Created | Retrieved | Item, secret: str | None = None
    ) -> WebhookEndpoint:
        return WebhookEndpoint(
            data.id,
            data.kind,
            data.url or None,
            data.state,
            data.health,
            tuple(data.event_types),
            secret or None,
        )

    @staticmethod
    def _endpoint_id(value: str) -> str:
        if isinstance(value, str):
            try:
                return str(UUID(value))
            except ValueError:
                pass
        raise InvalidParameter("endpoint_id", "use a webhook endpoint UUID")
