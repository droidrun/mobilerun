"""Opt-in resource smoke tests; each case retains its own billing and cleanup rules."""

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
from mobilerun_core import AsyncMobilerun, ConnectProxyRef, HttpProxy, ProxyStatus
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.resources import mailboxes, numbers
from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import get_settings
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.core.proxy import CloudRotatingProxy, list_connect_proxies
from mobilerun.models.billing import Billing
from tests.support.smoke_settings import CLOUD_ID, SERIAL


async def _approve_owned_cloud_changes(
    action: str, arguments: dict[str, object]
) -> bool:
    """Permit a disposable minute phone and replacement with borrowed proxy capacity."""
    if action == "device.create_cloud":
        return arguments.get("plan") == "minute" and arguments.get("keep") is False
    return action == "device.set_proxy"


def _cloud(*, create: bool = False) -> AsyncMobilerun:
    return AsyncMobilerun(
        bearer=LoginStore.from_settings().resolve_api_key(),
        base_url=get_settings().MOBILERUN_CLOUD_BASE_URL,
        hitl_gate=_approve_owned_cloud_changes if create else None,
    )


async def _existing_proxy() -> ConnectProxyRef:
    async for product in list_connect_proxies(billing=Billing.NO_COMMERCE):
        if product.status == "active":
            return product.ref
    pytest.skip("No existing active Connect proxy; this smoke does not buy one")


async def _verify_terminated(core: AsyncMobilerun, device_id: str) -> None:
    async with asyncio.timeout(30):
        while any(
            item.device_id == device_id and item.state != "terminated"
            for item in await core.list_cloud_devices()
        ):
            await asyncio.sleep(1)


@pytest.mark.smoke_cloud
def test_free_clients_no_commerce(real_env):
    async def run():
        async with _cloud() as core:
            assert isinstance(await core.list_cloud_devices(), list)
        async with cloud_client(billing=Billing.NO_COMMERCE) as client:
            assert isinstance(
                await numbers.Numbers(
                    client=client, billing=Billing.NO_COMMERCE
                ).list(),
                list,
            )
            assert isinstance(
                await mailboxes.Mailboxes(
                    client=client, billing=Billing.NO_COMMERCE
                ).list(),
                list,
            )
        assert isinstance(
            [item async for item in list_connect_proxies(billing=Billing.NO_COMMERCE)],
            list,
        )

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_paid_minute_phone_released(real_env, record_property):
    async def run():
        proxy = await _existing_proxy()
        started = time.monotonic()
        name = f"client-billing-minute-smoke-{uuid4().hex}"
        record_property("device_name", name)
        async with _cloud(create=True) as core:
            async with await core.create_cloud(
                plan="minute", proxy=proxy, name=name, ready_timeout=180
            ) as phone:
                device_id = phone.device_id
                record_property("created_device", device_id)
                record = await core.cloud_device(device_id).refresh()
                assert record.device_id == device_id and record.ready
                assert record.billing_strategy == "minute"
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
        adapter = numbers.Numbers(billing="no_commerce")
        await adapter.list()
        countries = await adapter.countries()
        assert countries.data.items
        await adapter.capacity(countries.data.items[0].country)
        await mailboxes.Mailboxes(billing="no_commerce").list()
        await mailboxes.Mailboxes(billing="no_commerce").capacity()

    run_check(exercise())


@pytest.mark.smoke_cloud
def test_paid_number_create_release_and_sms(real_env, record_property):
    async def exercise():
        adapter = numbers.Numbers(billing="included")
        countries = await adapter.countries()
        country = next(
            (item.country for item in countries.data.items if item.in_stock), None
        )
        if not country:
            pytest.skip("No phone numbers in stock")
        label = f"smoke-{uuid4().hex}"
        record_property("number_label", label)
        number = CloudPhoneNumber(country=country, billing="paid", label=label)
        try:
            await number
            record_property("created_number", number.id)
            # Poll for provisioning without creating any further resources.
            info = None
            for _ in range(30):
                info = (await adapter.retrieve(number.id)).data
                if info.state != "provisioning":
                    break
                await asyncio.sleep(2)
            if info.state != "active" or not info.actions.send or not info.phone_number:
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
            await number.close()
        await _verify_released_number(number.id)
        record_property("released_number", number.id)

    run_check(exercise())


async def _verify_released_number(number_id: str) -> None:
    remaining = next(
        (
            item
            for item in await numbers.Numbers(billing=Billing.NO_COMMERCE).list()
            if item.id == number_id
        ),
        None,
    )
    assert (
        remaining is None
        or remaining.cancel_at_period_end
        or remaining.state in ("expired", "failed")
    )


@pytest.mark.smoke_cloud
def test_paid_mailbox_create_release(real_env, record_property):
    async def exercise():
        label = f"smoke-{uuid4().hex}"
        record_property("mailbox_label", label)
        mailbox = CloudMailbox(billing="paid", label=label)
        try:
            await mailbox
            record_property("created_mailbox", mailbox.id)
            await mailboxes.Mailboxes(billing="included").retrieve(mailbox.id)
            # Receiving real email requires an external sender, which this SDK lacks.
            record_property(
                "email_flow", "not run: no authorized outbound email transport"
            )
        finally:
            await mailbox.close()
        remaining = next(
            (
                item
                for item in await mailboxes.Mailboxes(
                    billing=Billing.NO_COMMERCE
                ).list()
                if item.id == mailbox.id
            ),
            None,
        )
        assert (
            remaining is None
            or remaining.cancel_at_period_end
            or remaining.status in ("archived", "billing_error")
        )
        record_property("released_mailbox", mailbox.id)

    run_check(exercise())


@pytest.mark.smoke_cloud
def test_existing_mailbox_messages(real_env):
    async def exercise():
        existing = await CloudMailbox.list(billing=Billing.NO_COMMERCE)
        if not existing:
            pytest.skip("No existing mailbox available")
        mailbox = existing[0]
        try:
            assert isinstance(await mailbox.messages(), list)
        finally:
            await mailbox.close()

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
            "--billing",
            "no_commerce",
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
def test_paid_number_attach_detach_and_release(real_env, record_property):
    async def exercise():
        countries = await numbers.Numbers(billing=Billing.NO_COMMERCE).countries()
        country = next(
            (item.country for item in countries.data.items if item.in_stock), None
        )
        if country is None:
            pytest.skip("No phone numbers in stock")
        initial_proxy = await _existing_proxy()
        name = f"mobilerun-number-smoke-{uuid4().hex}"
        record_property("device_name", name)
        async with _cloud(create=True) as core:
            async with await core.create_cloud(
                plan="minute", proxy=initial_proxy, name=name
            ) as phone:
                phone_id = phone.device_id
                record_property("created_phone", phone_id)
                label = f"smoke-{uuid4().hex}"
                record_property("number_label", label)
                number = CloudPhoneNumber(
                    country=country, billing=Billing.PAID, label=label
                )
                started = time.monotonic()
                try:
                    await number
                    record_property("created_number", number.id)
                    await number.wait_ready()
                    record_property("number_ready_seconds", time.monotonic() - started)
                    await number.attach(phone)
                    assert number.device_id == phone_id
                    async with cloud_client(billing=Billing.NO_COMMERCE) as client:
                        remote = await client.devices.number.retrieve(phone_id)
                        assert remote.binding and remote.binding.number_id == number.id
                        assert await number.detach()
                        assert number.device_id is None
                        remote = await client.devices.number.retrieve(phone_id)
                        assert remote.binding is None
                finally:
                    # Close while the phone still exists so it can detach an owned link.
                    await number.close()
                await _verify_released_number(number.id)
                record_property("released_number", number.id)

                # A switch uses another existing product, never an implicit purchase.
                try:
                    replacement = await CloudRotatingProxy.select("DE", device=phone)
                except LookupError:
                    record_property("proxy_switch", "not run: no active DE proxy")
                else:
                    if replacement.id == initial_proxy.id:
                        record_property("proxy_switch", "not run: same proxy ID")
                    else:
                        await phone.set_proxy(
                            replacement.as_device_proxy(), replace=True
                        )
                        status = await phone.proxy_status()
                        assert status.connected and status.reference == replacement.id
                        record_property("proxy_switch", "DE: active")
            await _verify_terminated(core, phone_id)
            record_property("terminated_phone", phone_id)

    asyncio.run(exercise())


@pytest.mark.smoke_cloud
def test_connected_phone_exposes_core_proxy_status(cloud_ready):
    async def run():
        async with _cloud() as core:
            async with await core.connect(CLOUD_ID, backend="cloud") as phone:
                assert phone.supports("proxy_status")
                assert isinstance(await phone.proxy_status(), ProxyStatus)
                assert await phone.screenshot_bytes()

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_list_and_existing_status(cloud_ready):
    async def run():
        async for product in list_connect_proxies(billing=Billing.NO_COMMERCE):
            assert product.ref.id and product.status
        async with _cloud() as core:
            async with await core.connect(CLOUD_ID, backend="cloud") as phone:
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
            "--billing",
            "no_commerce",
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


@pytest.mark.smoke_device
def test_local_proxy_cleared(local_ready):
    async def approve_proxy(action: str, _arguments: dict[str, object]) -> bool:
        return action in {"device.set_proxy", "device.clear_proxy"}

    async def run():
        proxy = HttpProxy("127.0.0.1", 8888)
        configured = ProxyStatus(True, "http", f"{proxy.host}:{proxy.port}")
        async with AsyncMobilerun(hitl_gate=approve_proxy) as core:
            async with await core.connect(
                SERIAL, backend="local-android-adb", portal_mode="disabled"
            ) as device:
                if (await device.proxy_status()).connected:
                    pytest.skip("Preserving the emulator's existing proxy")
                try:
                    await device.set_proxy(proxy)
                    assert await device.proxy_status() == configured
                finally:
                    # Re-read even if the write failed; never clear an unrelated value.
                    if await device.proxy_status() == configured:
                        await device.clear_proxy()
                assert not (await device.proxy_status()).connected

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_paid_create_with_proxy(real_env, record_property):
    async def run():
        try:
            proxy = await CloudRotatingProxy.select("DE", billing=Billing.NO_COMMERCE)
        except LookupError:
            pytest.skip("No active German residential proxy available for safe reuse")
        name = f"proxy-smoke-{uuid4().hex}"
        record_property("device_name", name)
        record_property("borrowed_proxy", proxy.id)
        async with _cloud(create=True) as core:
            async with await core.create_cloud(
                proxy=proxy.as_device_proxy(), plan="minute", name=name
            ) as device:
                device_id = device.device_id
                record_property("device_id", device_id)
                assert (await device.proxy_status()).connected
            await _verify_terminated(core, device_id)
            record_property("released_device", device_id)

    asyncio.run(run())
