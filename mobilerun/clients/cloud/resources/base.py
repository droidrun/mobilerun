"""Connection ownership and the SDK error boundary for account resources."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any

from mobilerun.clients.cloud.billing import operations, policy
from mobilerun.config.settings import get_settings
from mobilerun.models.billing import Billing, ResourcePlan

if TYPE_CHECKING:
    from mobilerun_sdk import AsyncMobilerun


class CloudResource:
    """Bind authorization and connection settings once; never close a borrowed SDK."""

    def __init__(
        self,
        *,
        billing: Billing | str | None = None,
        client: AsyncMobilerun | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._billing = get_settings().MOBILERUN_BILLING if billing is None else billing
        self._sdk = client
        self._api_key = api_key
        self._base_url = base_url

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name, method in vars(cls).items():
            if name.startswith("_") or not inspect.isfunction(method):
                continue
            key = f"{cls.__name__}.{name}"
            if key not in operations.OPERATIONS:
                raise TypeError(
                    f"{key} has no billing entry. "
                    "Add it to mobilerun/clients/cloud/billing/operations.py"
                )

    def _authorize(
        self,
        key: str,
        billing: Billing | str | None = None,
        *,
        plan: ResourcePlan | str | None = None,
    ) -> Billing:
        """Check the operation before transport and return its effective billing mode."""
        mode = self._billing if billing is None else billing
        return policy.require(key, mode, plan=plan)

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
    async def _request(self, key: str, mode: Billing) -> AsyncIterator[AsyncMobilerun]:
        from mobilerun.clients.cloud.transport.client import use_cloud_client

        async with use_cloud_client(
            self._sdk, self._api_key, self._base_url, billing=mode
        ) as sdk:
            with self._errors(key):
                yield sdk
