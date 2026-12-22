"""Opt-in resource smoke tests with explicit cleanup."""

import asyncio
import json
import os
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from mobilerun_core import AsyncMobilerun, ProxyStatus
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.billing.checkout import checkout
from mobilerun.errors import PaymentRequired
from tests.support.smoke_phone import open_smoke_phone
from tests.support.smoke_settings import CLOUD_ID


async def _existing_proxy(run: AsyncMobilerun):
    async for product in run.proxies.list():
        if product.status == "active":
            return product
    pytest.skip("No existing active Connect proxy; this smoke does not buy one")


async def _verify_terminated(core: AsyncMobilerun, device_id: str) -> None:
    async with asyncio.timeout(30):
        while any(
            item.id == device_id and item.state != "terminated"
            for item in await core.devices.list_cloud()
        ):
            await asyncio.sleep(1)


@pytest.mark.smoke_cloud
def test_read_only_clients(real_env):
    async def run():
        async with AsyncMobilerun() as core:
            assert isinstance(await core.devices.list_cloud(), list)
            for listing in (
                core.phone_numbers.list(),
                core.mailboxes.list(),
                core.proxies.list(),
            ):
                async for item in listing:
                    assert item.id

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_paid_minute_phone_released(real_env, record_property):
    async def run():
        started = time.monotonic()
        name = f"client-minute-smoke-{uuid4().hex}"
        record_property("device_name", name)
        async with AsyncMobilerun() as core:
            proxy = await _existing_proxy(core)
            async with open_smoke_phone(
                core, proxy=proxy, name=name, ready_timeout=180
            ) as phone:
                device_id = phone.device_id
                record_property("created_device", device_id)
                record = await core.devices.get_cloud(device_id).refresh()
                assert record.id == device_id and record.ready
            await _verify_terminated(core, device_id)
        record_property("terminated_device", device_id)
        record_property("elapsed_seconds", round(time.monotonic() - started, 2))
        record_property(
            "billing_plan", "minute; actual monetary debit not exposed by this API"
        )

    asyncio.run(run())


def run_check(coro):
    try:
        return asyncio.run(coro)
    except APIStatusError as exc:
        pytest.fail(
            f"Communications API returned HTTP {exc.status_code}; response omitted"
        )


@pytest.mark.smoke_cloud
def test_free_lists_countries_and_capacity(real_env):
    async def exercise():
        async with AsyncMobilerun() as run:
            await anext(run.phone_numbers.list(), None)
            countries = await run.client.numbers.countries()
            assert countries.data.items
            await run.client.numbers.capacity(country=countries.data.items[0].country)
            await anext(run.mailboxes.list(), None)
            await run.client.mailboxes.capacity()

    run_check(exercise())


@pytest.mark.smoke_cloud
def test_paid_number_create_release_and_sms(created_resource, record_property):
    async def exercise():
        async with AsyncMobilerun() as run:
            countries = await run.client.numbers.countries()
            country = next(
                (item.country for item in countries.data.items if item.in_stock), None
            )
            if not country:
                pytest.skip("No phone numbers in stock")
            label = f"smoke-{uuid4().hex}"
            record_property("number_label", label)
            try:
                number = await checkout(
                    run, run.phone_numbers.create(country=country, label=label)
                )
            except PaymentRequired as error:
                pending = await run.phone_numbers.connect(error.resource_id)
                try:
                    await pending.release()
                    created_resource.remove(("number", error.resource_id))
                    record_property("released_number", error.resource_id)
                finally:
                    await pending.aclose()
                pytest.skip("Phone number requires payment; pending number released")
            assert ("number", number.id) in created_resource
            try:
                record_property("created_number", number.id)
                info = (await run.client.numbers.retrieve(number.id)).data
                if (
                    info.state != "active"
                    or not info.actions.send
                    or not info.phone_number
                ):
                    record_property(
                        "sms_flow", "unavailable: number not active/send-enabled"
                    )
                else:
                    after = datetime.now(timezone.utc)
                    code = str(secrets.randbelow(900000) + 100000)
                    await number.send(
                        info.phone_number, "Mobilerun test verification: " + code
                    )
                    received = await number.wait_for_code(timeout=60, after=after)
                    if received != code:
                        pytest.fail("SMS verification did not match; values omitted")
                    record_property("sms_flow", "verified")
            finally:
                try:
                    await number.release()
                    created_resource.remove(("number", number.id))
                finally:
                    await number.aclose()
            await _verify_released_number(run, number.id)
            record_property("released_number", number.id)

    run_check(exercise())


async def _verify_released_number(run: AsyncMobilerun, number_id: str) -> None:
    remaining = await anext(
        (item async for item in run.phone_numbers.list() if item.id == number_id),
        None,
    )
    if remaining is not None:
        info = (await run.client.numbers.retrieve(number_id)).data
        assert info.cancel_at_period_end or info.state in ("expired", "failed")
        await remaining.aclose()


@pytest.mark.smoke_cloud
def test_paid_mailbox_create_release(created_resource, record_property):
    async def exercise():
        async with AsyncMobilerun() as run:
            label = f"smoke-{uuid4().hex}"
            record_property("mailbox_label", label)
            mailbox = await checkout(run, run.mailboxes.create(label=label))
            assert ("mailbox", mailbox.id) in created_resource
            try:
                record_property("created_mailbox", mailbox.id)
                borrowed = await run.mailboxes.connect(mailbox.id)
                await borrowed.aclose()
                record_property(
                    "email_flow", "not run: no authorized outbound email transport"
                )
            finally:
                try:
                    await mailbox.release()
                    created_resource.remove(("mailbox", mailbox.id))
                finally:
                    await mailbox.aclose()
            remaining = await anext(
                (item async for item in run.mailboxes.list() if item.id == mailbox.id),
                None,
            )
            if remaining is not None:
                info = (await run.client.mailboxes.retrieve(mailbox.id)).data
                assert info.cancel_at_period_end or info.status in (
                    "archived",
                    "billing_error",
                )
                await remaining.aclose()
            record_property("released_mailbox", mailbox.id)

    run_check(exercise())


@pytest.mark.smoke_cloud
def test_existing_mailbox_messages(real_env):
    async def exercise():
        async with AsyncMobilerun() as run:
            existing = await anext(run.mailboxes.list(), None)
            if existing is None:
                pytest.skip("No existing mailbox available")
            mailbox = await run.mailboxes.connect(existing.id)
            try:
                assert isinstance(await mailbox.messages(), list)
            finally:
                await mailbox.aclose()

    asyncio.run(exercise())


@pytest.mark.smoke_cloud
def test_number_included_all_countries(real_env):
    if not os.getenv("MOBILERUN_API_KEY"):
        pytest.skip("Cloud API key is not set")
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("mobilerun")),
            "number",
            "included",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, "Cloud CLI failed (output withheld)"
    entries = json.loads(result.stdout)
    assert isinstance(entries, list)
    assert all(set(entry) == {"country", "remaining"} for entry in entries)
    assert all(
        isinstance(entry["country"], str)
        and (entry["remaining"] is None or isinstance(entry["remaining"], int))
        for entry in entries
    )


@pytest.mark.smoke_cloud
def test_paid_number_attach_detach_and_release(created_resource, record_property):
    async def exercise():
        name = f"mobilerun-number-smoke-{uuid4().hex}"
        record_property("device_name", name)
        async with AsyncMobilerun() as core:
            countries = await core.client.numbers.countries()
            country = next(
                (item.country for item in countries.data.items if item.in_stock), None
            )
            if country is None:
                pytest.skip("No phone numbers in stock")
            initial_proxy = await _existing_proxy(core)
            async with open_smoke_phone(core, proxy=initial_proxy, name=name) as phone:
                phone_id = phone.device_id
                record_property("created_phone", phone_id)
                label = f"smoke-{uuid4().hex}"
                record_property("number_label", label)
                started = time.monotonic()
                number = await checkout(
                    core, core.phone_numbers.create(country=country, label=label)
                )
                assert ("number", number.id) in created_resource
                try:
                    record_property("created_number", number.id)
                    record_property("number_ready_seconds", time.monotonic() - started)
                    await number.attach(phone)
                    assert number.device_id == phone_id
                    remote = await core.client.devices.number.retrieve(phone_id)
                    assert remote.binding and remote.binding.number_id == number.id
                    assert await number.detach()
                    assert number.device_id is None
                    remote = await core.client.devices.number.retrieve(phone_id)
                    assert remote.binding is None
                finally:
                    try:
                        await number.detach()
                        await number.release()
                        created_resource.remove(("number", number.id))
                    finally:
                        await number.aclose()
                await _verify_released_number(core, number.id)
                record_property("released_number", number.id)

                # A switch uses another existing product, never an implicit purchase.
                replacement = await anext(
                    (
                        p
                        async for p in core.proxies.list(
                            country="de", type=["residential"]
                        )
                        if p.status == "active"
                    ),
                    None,
                )
                if replacement is None:
                    record_property("proxy_switch", "not run: no active DE proxy")
                else:
                    if replacement.id == initial_proxy.id:
                        record_property("proxy_switch", "not run: same proxy ID")
                    else:
                        await phone.set_proxy(replacement, replace=True)
                        status = await phone.proxy_status()
                        assert status.connected and status.reference == replacement.id
                        record_property("proxy_switch", "DE: active")
            await _verify_terminated(core, phone_id)
            record_property("terminated_phone", phone_id)

    asyncio.run(exercise())


@pytest.mark.smoke_cloud
def test_connected_phone_exposes_core_proxy_status(cloud_ready):
    async def run():
        async with AsyncMobilerun() as core:
            async with await core.devices.connect(CLOUD_ID, backend="cloud") as phone:
                assert phone.supports("proxy_status")
                assert isinstance(await phone.proxy_status(), ProxyStatus)
                assert await phone.screenshot_bytes()

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_list_and_existing_status(cloud_ready):
    async def run():
        async with AsyncMobilerun() as core:
            async for product in core.proxies.list():
                assert product.id and product.status
            async with await core.devices.connect(CLOUD_ID, backend="cloud") as phone:
                assert isinstance((await phone.proxy_status()).connected, bool)

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_proxy_list_included_json(real_env):
    if not os.getenv("MOBILERUN_API_KEY"):
        pytest.skip("Cloud API key is not set")
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("mobilerun")),
            "proxy",
            "list",
            "--included",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, "Cloud CLI failed (output withheld)"
    entries = json.loads(result.stdout)
    assert isinstance(entries, list)
    assert all(set(entry) == {"id", "country", "status", "type"} for entry in entries)


@pytest.mark.smoke_cloud
def test_paid_create_with_proxy(real_env, record_property):
    async def run():
        name = f"proxy-smoke-{uuid4().hex}"
        record_property("device_name", name)
        async with AsyncMobilerun() as core:
            proxy = await anext(
                (
                    p
                    async for p in core.proxies.list(country="de", type=["residential"])
                    if p.status == "active"
                ),
                None,
            )
            if proxy is None:
                pytest.skip(
                    "No active German residential proxy available for safe reuse"
                )
            record_property("borrowed_proxy", proxy.id)
            async with open_smoke_phone(core, proxy=proxy, name=name) as device:
                device_id = device.device_id
                record_property("device_id", device_id)
                assert (await device.proxy_status()).connected
            await _verify_terminated(core, device_id)
            record_property("released_device", device_id)

    asyncio.run(run())
