"""Cloud tasks spend credits; select explicitly and keep the step limit low."""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import pytest
from mobilerun_core import AsyncDevice, AsyncMobilerun
from mobilerun_sdk import AsyncMobilerun as CloudSDK
from pydantic import BaseModel

from mobilerun.clients.cloud.resources.tasks import Tasks
from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings
from mobilerun.core.operator.cloud import CloudTaskOperator
from mobilerun.errors import CloudTaskTimeout
from mobilerun.models.billing import Billing
from tests.support.smoke_settings import CLOUD_ID

pytestmark = pytest.mark.smoke_cloud


class VisibleScreen(BaseModel):
    screen: str


@asynccontextmanager
async def _task_phone() -> AsyncIterator[tuple[AsyncDevice, CloudSDK]]:
    key = LoginStore.from_settings().resolve_api_key()
    base_url = get_settings().MOBILERUN_CLOUD_BASE_URL
    async with (
        cloud_client(key, base_url, billing=Billing.NO_COMMERCE) as client,
        AsyncMobilerun(bearer=key, base_url=base_url) as core,
        await core.connect(CLOUD_ID, backend="cloud") as device,
    ):
        try:
            yield device, client
        finally:
            await device.key("home")


def test_cloud_do_and_expect(cloud_ready):
    async def run():
        async with _task_phone() as (device, client):
            operator = CloudTaskOperator(
                client=client, extensions=(), billing=Billing.PAID
            )
            start = time.monotonic()
            result = await operator.do(device, "Open the Settings app", max_steps=3)
            print(
                f"do task_id={result.task_id} duration={time.monotonic() - start:.1f}s success={result.success}"
            )
            assert result.success
            start = time.monotonic()
            verdict = await operator.expect(device, "The Settings app is open")
            print(
                f"expect task_id={verdict.task.task_id} duration={time.monotonic() - start:.1f}s passed={verdict.passed}"
            )
            assert verdict.passed

    asyncio.run(run())


def test_cloud_typed_output(cloud_ready):
    async def run():
        async with _task_phone() as (device, client):
            operator = CloudTaskOperator(
                client=client,
                extensions=(),
                billing=Billing.PAID,
                on_task_started=lambda task_id: print(
                    f"typed task_id={task_id}", flush=True
                ),
            )
            started = time.monotonic()
            result = await operator.do(
                device,
                "Describe the current screen briefly",
                output=VisibleScreen,
                max_steps=1,
            )
            print(
                f"typed duration={time.monotonic() - started:.1f}s success={result.success}"
            )
            assert result.success and isinstance(result.output, VisibleScreen)
            assert result.task_id
            assert (
                await Tasks(client=client, billing=Billing.NO_COMMERCE).trajectory(
                    result.task_id
                )
                is not None
            )
            assert (
                await Tasks(client=client, billing=Billing.NO_COMMERCE).screenshots(
                    result.task_id
                )
                is not None
            )

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True], ids=["timeout", "cancel"])
def test_cloud_do_timeout_stops_task(cloud_ready, cancel):
    async def run():
        async with _task_phone() as (device, client):
            task_ids: list[str] = []
            started = asyncio.Event()

            def task_started(task_id: str) -> None:
                task_ids.append(task_id)
                print(f"task_id={task_id}", flush=True)
                started.set()

            operator = CloudTaskOperator(
                client=client,
                extensions=(),
                billing=Billing.PAID,
                on_task_started=task_started,
            )
            pending = asyncio.create_task(
                operator.do(
                    device,
                    "Open the Settings app, then open About phone, then scroll to the bottom",
                    max_steps=5,
                    timeout=30 if cancel else 5,
                )
            )
            try:
                if cancel:
                    await asyncio.wait_for(started.wait(), 20)
                    pending.cancel()
                with pytest.raises(
                    asyncio.CancelledError if cancel else CloudTaskTimeout
                ):
                    await pending
            finally:
                if not pending.done():
                    pending.cancel()
                    with suppress(asyncio.CancelledError):
                        await pending
            assert task_ids
            for _ in range(20):
                status = await Tasks(client=client, billing=Billing.NO_COMMERCE).status(
                    task_ids[0]
                )
                print(f"task_id={task_ids[0]} status={status.status}", flush=True)
                if status.status in {"cancelled", "stopped", "failed", "completed"}:
                    break
                await asyncio.sleep(1)
            assert status.status in {"cancelled", "stopped", "failed"}

    asyncio.run(run())
