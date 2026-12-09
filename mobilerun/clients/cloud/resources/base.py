"""Connection ownership and the SDK error boundary for account resources."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Literal

from mobilerun.errors.base import InvalidParameter
from mobilerun.models.resource_plan import ResourcePlan


def validate_id(value: object, parameter: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise InvalidParameter(parameter, "use a non-empty string")


def validate_literal(
    value: object, parameter: str, choices: tuple[object, ...]
) -> None:
    if not isinstance(value, str) or value not in choices:
        raise InvalidParameter(parameter, "use a supported value")


def validate_positive_int(value: object, parameter: str) -> None:
    if type(value) is not int or value < 1:
        raise InvalidParameter(parameter, "use a positive integer")


def validate_timeout(value: object, parameter: str = "payment_timeout") -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value < float("inf")
    ):
        raise InvalidParameter(parameter, "use a positive finite number")


def allocation_preference(
    plan: ResourcePlan | str | None, params: Mapping[str, object]
) -> Literal["included", "included_only", "rent"]:
    if plan is not None:
        validate_literal(plan, "plan", tuple(p.value for p in ResourcePlan))
    for key in ("extra_body", "extra_query"):
        value = params.get(key)
        if (
            isinstance(value, Mapping)
            and {"billing_preference", "billingPreference"} & value.keys()
        ):
            raise InvalidParameter(
                "billing_preference", "use plan to select an allocation preference"
            )
    return (ResourcePlan.AUTO if plan is None else ResourcePlan(plan)).sdk_preference


if TYPE_CHECKING:
    from mobilerun_sdk import AsyncMobilerun


class CloudResource:
    """Bind authorization and connection settings once; never close a borrowed SDK."""

    def __init__(
        self,
        *,
        client: AsyncMobilerun | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._sdk = client
        self._api_key = api_key
        self._base_url = base_url

    @staticmethod
    @contextmanager
    def _errors(
        key: str | None = None, *, label: str = "Cloud request"
    ) -> Iterator[None]:
        import httpx
        from mobilerun_sdk import APIError

        from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper

        try:
            yield
        except (APIError, httpx.HTTPError, httpx.InvalidURL) as exc:
            failure = CloudErrorMapper.from_exception(exc, key, label=label)
        else:
            return
        try:
            raise failure from None
        finally:
            # contextlib throws the original into this generator, so Python
            # can still set its implicit context outside the except block.
            failure.__context__ = None

    @asynccontextmanager
    async def _request(self, key: str) -> AsyncIterator[AsyncMobilerun]:
        from mobilerun.clients.cloud.transport.client import use_cloud_client

        async with use_cloud_client(self._sdk, self._api_key, self._base_url) as sdk:
            with self._errors(key):
                yield sdk
