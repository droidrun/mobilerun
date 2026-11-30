"""Shared SDK lifetime, paging, and JSON boundary for sandbox transports."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from typing import Any

import httpx
from mobilerun_sdk import APIError, AsyncMobilerun

from mobilerun.clients.cloud.client import cloud_client
from mobilerun.clients.cloud.errors import CloudErrorMapper
from mobilerun.models.billing import Billing

from ...errors import FlowCapabilityError
from ...models import JSON


def unwrap(response: Any) -> Any:
    """Unwrap an SDK envelope without serializing its contents."""
    if isinstance(response, dict):
        return response.get("data", response)
    return getattr(response, "data", response)


def record_field(record: Any, attribute: str, alias: str) -> Any:
    """Read a field from an SDK model or from an already decoded record."""
    if isinstance(record, dict):
        return record[alias]
    if not hasattr(record, attribute):
        raise KeyError(alias)
    return getattr(record, attribute)


def json_record(response: Any) -> Any:
    """Encode one SDK model using the public JSON field names."""
    if hasattr(response, "model_dump"):
        return response.model_dump(by_alias=True, mode="json")
    return response


def json_data(response: Any) -> Any:
    """Encode and unwrap an SDK response at the JSON boundary."""
    return unwrap(json_record(response))


@asynccontextmanager
async def sdk_context(
    billing: Billing,
    client: AsyncMobilerun | None,
    operation: str = "Cloud function request",
) -> AsyncIterator[AsyncMobilerun]:
    async with (
        nullcontext(client) if client is not None else cloud_client(billing=billing)
    ) as sdk:
        try:
            yield sdk
        except (APIError, httpx.HTTPError) as exc:
            raise CloudErrorMapper.from_exception(exc, operation) from None


async def collect_pages(
    method: Callable[..., Awaitable[Any]],
    *args: Any,
    limit: int | None = None,
    omit_none: bool = False,
    **kwargs: Any,
) -> list[Any]:
    if limit is not None and limit <= 0:
        return []
    result: list[Any] = []
    page = 1
    while True:
        data = unwrap(await method(*args, page=page, page_size=100, **kwargs))
        if not hasattr(data, "items") or not hasattr(data, "pagination"):
            # JSON-compatible envelopes supplied by decoded response providers.
            data = json_data(data)
        items = record_field(data, "items", "items")
        pagination = record_field(data, "pagination", "pagination")
        result.extend(item for item in items if not omit_none or item is not None)
        if not record_field(pagination, "has_next", "hasNext") or (
            limit is not None and len(result) >= limit
        ):
            return result if limit is None else result[:limit]
        page += 1


def workflow_parameters(params: JSON, allowed: set[str]) -> JSON:
    if not isinstance(params, dict) or not params.keys() <= allowed:
        raise FlowCapabilityError(
            operation="Workflow parameters", code="request_failed"
        )
    return params
