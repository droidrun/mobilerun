"""Manage disposable minute phones by confirmed ID only."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from mobilerun_core import ConnectProxyRef, Device, HitlGate
from mobilerun_core.domains import CloudDevices
from mobilerun_sdk import AsyncMobilerun

_VERIFY_TIMEOUT_S = 30.0


@asynccontextmanager
async def open_smoke_phone(
    run: AsyncMobilerun,
    *,
    device_id: str | None = None,
    name: str | None = None,
    proxy: ConnectProxyRef | None = None,
    ready_timeout: float = 300,
    hitl_gate: HitlGate | None = None,
) -> AsyncIterator[Device]:
    """Borrow by ID or create, wait and always terminate a newly owned ID."""
    devices = CloudDevices(client=run, hitl_gate=hitl_gate)
    if device_id is not None:
        if name is not None or proxy is not None:
            raise ValueError("A borrowed smoke phone takes only a device ID")
        async with await devices.get(device_id) as borrowed:
            yield borrowed
        return
    if not name or proxy is None:
        raise ValueError("A disposable smoke phone requires a name and Connect proxy")
    writes = run.with_options(max_retries=0).devices
    created = await writes.create(
        name=name,
        proxy={"connect": {"id": proxy.id}},
        billing="minute",
        device_type="android_cloud_phone",
        idempotency_key=str(uuid4()),
    )
    owned_id = created.id
    try:
        try:
            async with asyncio.timeout(ready_timeout):
                ready = await run.devices.wait_ready(owned_id, timeout=ready_timeout)
                if ready.id != owned_id or ready.state != "ready":
                    raise RuntimeError("Unexpected phone readiness response")
            async with await devices.get(owned_id) as phone:
                yield phone
        finally:
            await writes.terminate(owned_id)
            try:
                async with asyncio.timeout(_VERIFY_TIMEOUT_S):
                    while any(
                        [
                            item.id == owned_id and item.info().state != "terminated"
                            async for item in devices.list()
                        ]
                    ):
                        await asyncio.sleep(1)
            except TimeoutError as exc:
                raise AssertionError(
                    f"Could not verify termination of smoke phone {owned_id}"
                ) from exc
    except BaseException as exc:
        exc.add_note(f"Smoke phone ID: {owned_id}")
        raise
