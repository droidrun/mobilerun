"""Manage smoke phones without inferring ownership from inventory names."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from mobilerun_core import AsyncDevice, AsyncMobilerun
from mobilerun_core.config import DEFAULT_CLOUD_READY_TIMEOUT_S
from mobilerun_core.resources.proxy import Proxy

_VERIFY_TIMEOUT_S = 30.0


@asynccontextmanager
async def open_smoke_phone(
    run: AsyncMobilerun,
    *,
    device_id: str | None = None,
    name: str | None = None,
    proxy: Proxy | None = None,
    ready_timeout: float = DEFAULT_CLOUD_READY_TIMEOUT_S,
) -> AsyncIterator[AsyncDevice]:
    """Borrow by ID, or create a minute phone and verify its lease cleanup."""
    if device_id is not None:
        if name is not None or proxy is not None:
            raise ValueError("A borrowed smoke phone takes only a device ID")
        async with await run.devices.connect(device_id, backend="cloud") as borrowed:
            yield borrowed
        return
    if name is None or proxy is None:
        raise ValueError("A disposable smoke phone requires a name and Connect proxy")

    # Core rolls back known IDs if create cannot return a device. An ambiguous
    # create must never lead to an inventory search or deletion by name.
    device = await run.devices.create_cloud(
        device_type="android_cloud_phone",
        name=name,
        proxy={"connect": {"id": proxy.id}},
        billing="minute",
        keep=True,
        ready_timeout=ready_timeout,
    )
    owned_id = device.device_id
    try:
        try:
            yield device
        finally:
            try:
                await device.aclose()
            finally:
                await run.devices.get_cloud(owned_id).terminate()
            try:
                async with asyncio.timeout(_VERIFY_TIMEOUT_S):
                    while any(
                        item.id == owned_id and item.state != "terminated"
                        for item in await run.devices.list_cloud()
                    ):
                        await asyncio.sleep(1)
            except TimeoutError as exc:
                raise AssertionError(
                    f"Could not verify termination of smoke phone {owned_id}"
                ) from exc
    except BaseException as exc:
        exc.add_note(f"Smoke phone ID: {owned_id}")
        raise
