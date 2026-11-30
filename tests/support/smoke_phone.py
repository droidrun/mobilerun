"""Manage smoke phones without inferring ownership from inventory names."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mobilerun_core import AsyncDevice, AsyncMobilerun, ConnectProxyRef
from mobilerun_core.config import DEFAULT_CLOUD_READY_TIMEOUT_S

from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models import Billing

_VERIFY_TIMEOUT_S = 30.0


@asynccontextmanager
async def open_smoke_phone(
    run: AsyncMobilerun,
    *,
    device_id: str | None = None,
    name: str | None = None,
    proxy: ConnectProxyRef | None = None,
    ready_timeout: float = DEFAULT_CLOUD_READY_TIMEOUT_S,
) -> AsyncIterator[AsyncDevice]:
    """Borrow by ID, or create a minute phone and verify its lease cleanup."""
    if device_id is not None:
        if name is not None or proxy is not None:
            raise ValueError("A borrowed smoke phone takes only a device ID")
        async with await run.connect(device_id, backend="cloud") as borrowed:
            yield borrowed
        return
    if name is None or proxy is None:
        raise ValueError("A disposable smoke phone requires a name and Connect proxy")

    # Core rolls back known IDs if create cannot return a lease. An ambiguous
    # create must never lead to an inventory search or deletion by name.
    device = await run.create_cloud(
        name=name,
        proxy=proxy,
        plan=BillingPolicy.cloud_phone_plan("minute", billing=Billing.PAID),
        keep=False,
        ready_timeout=ready_timeout,
    )
    owned_id = device.device_id
    try:
        try:
            yield device
        finally:
            await device.aclose()
            try:
                async with asyncio.timeout(_VERIFY_TIMEOUT_S):
                    while any(
                        item.device_id == owned_id and item.state != "terminated"
                        for item in await run.list_cloud_devices()
                    ):
                        await asyncio.sleep(1)
            except TimeoutError as exc:
                raise AssertionError(
                    f"Could not verify termination of smoke phone {owned_id}"
                ) from exc
    except BaseException as exc:
        exc.add_note(f"Smoke phone ID: {owned_id}")
        raise
