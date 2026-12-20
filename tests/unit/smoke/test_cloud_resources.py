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
from mobilerun_core import ConnectProxyRef, HttpProxy, LocalDevices, ProxyStatus
from mobilerun_core.domains import CloudDevices
from mobilerun_sdk import APIStatusError, AsyncMobilerun, AsyncPhoneNumber

from mobilerun.cli.mailbox import _wait_until_ready
from mobilerun.clients.cloud.resources import mailboxes, numbers
from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.core.phone_number import cloud, wait_for_code
from mobilerun.core.proxy import list_connect_proxies, select_rotating_proxy
from tests.support.smoke_phone import open_smoke_phone
from tests.support.smoke_settings import CLOUD_ID, SERIAL


async def _approve_owned_cloud_changes(
    action: str, arguments: dict[str, object]
) -> bool:
    """Permit a disposable minute phone and replacement with borrowed proxy capacity."""
    if action == "device.create_cloud":
        return arguments.get("plan") == "minute" and arguments.get("keep") is False
    return action == "device.set_proxy"


async def _existing_proxy() -> ConnectProxyRef:
    async for product in list_connect_proxies():
        if product.status == "active":
            return product.ref
    pytest.skip("No existing active Connect proxy; this smoke does not buy one")


async def _verify_terminated(core: AsyncMobilerun, device_id: str) -> None:
    async with asyncio.timeout(30):
        while any(
            item.id == device_id and item.state != "terminated"
            for item in [d.info() async for d in CloudDevices(client=core).list()]
        ):
            await asyncio.sleep(1)


@pytest.mark.smoke_cloud
def test_read_only_clients(real_env):
    async def run():
        async with cloud_client() as core:
            assert isinstance(
                [d.info() async for d in CloudDevices(client=core).list()], list
            )
        async with cloud_client() as client:
            assert isinstance(
                await numbers.Numbers(client=client).list(),
                list,
            )
            assert isinstance(
                await mailboxes.Mailboxes(client=client).list(),
                list,
            )
        assert isinstance(
            [item async for item in list_connect_proxies()],
            list,
        )

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_paid_minute_phone_released(real_env, record_property):
    async def run():
        proxy = await _existing_proxy()
        started = time.monotonic()
        name = f"client-minute-smoke-{uuid4().hex}"
        record_property("device_name", name)
        async with cloud_client() as core:
            async with open_smoke_phone(
                core,
                hitl_gate=_approve_owned_cloud_changes,
                proxy=proxy,
                name=name,
                ready_timeout=180,
            ) as phone:
                device_id = phone.id
                record_property("created_device", device_id)
                record = await core.devices.retrieve(device_id)
                assert record.id == device_id and record.state == "ready"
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
        adapter = numbers.Numbers()
        await adapter.list()
        countries = await adapter.countries()
        assert countries.data.items
        await adapter.capacity(countries.data.items[0].country)
        await mailboxes.Mailboxes().list()
        await mailboxes.Mailboxes().capacity()

    run_check(exercise())


@pytest.mark.smoke_cloud
def test_paid_number_create_release_and_sms(real_env, record_property):
    async def exercise():
        adapter = numbers.Numbers()
        countries = await adapter.countries()
        country = next(
            (item.country for item in countries.data.items if item.in_stock), None
        )
        if not country:
            pytest.skip("No phone numbers in stock")
        label = f"smoke-{uuid4().hex}"
        record_property("number_label", label)
        created = await adapter.create(country=country, label=label)
        number_id = created.data.number_id
        try:
            record_property("created_number", number_id)
            # Poll for provisioning without creating any further resources.
            info = None
            for _ in range(30):
                info = (await adapter.retrieve(number_id)).data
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
                await cloud.send(
                    number_id, info.phone_number, "Mobilerun test verification: " + code
                )
                async with cloud_client() as client:
                    received = await wait_for_code(
                        AsyncPhoneNumber(client, number_id), timeout=60, after=after
                    )
                if received != code:
                    pytest.fail("SMS verification did not match; values omitted")
                record_property("sms_flow", "verified")
        finally:
            await numbers.Numbers().delete(number_id)
        await _verify_released_number(number_id)
        record_property("released_number", number_id)

    run_check(exercise())


async def _verify_released_number(number_id: str) -> None:
    remaining = next(
        (item for item in await numbers.Numbers().list() if item.id == number_id),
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
        created = await mailboxes.Mailboxes().create(label=label)
        mailbox_id = created.data.id
        record_property("created_mailbox", mailbox_id)
        try:
            await _wait_until_ready(mailbox_id)
            await mailboxes.Mailboxes().retrieve(mailbox_id)
            # Receiving real email requires an external sender, which this SDK lacks.
            record_property(
                "email_flow", "not run: no authorized outbound email transport"
            )
        finally:
            await mailboxes.Mailboxes().delete(mailbox_id)
        remaining = next(
            (
                item
                for item in await mailboxes.Mailboxes().list()
                if item.id == mailbox_id
            ),
            None,
        )
        assert (
            remaining is None
            or remaining.cancel_at_period_end
            or remaining.status in ("archived", "billing_error")
        )
        record_property("released_mailbox", mailbox_id)

    run_check(exercise())


@pytest.mark.smoke_cloud
def test_existing_mailbox_messages(real_env):
    async def exercise():
        existing = await mailboxes.Mailboxes().list()
        if not existing:
            pytest.skip("No existing mailbox available")
        assert isinstance(await mailboxes.Mailboxes().messages(existing[0].id), list)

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
def test_paid_number_attach_detach_and_release(real_env, record_property):
    async def exercise():
        countries = await numbers.Numbers().countries()
        country = next(
            (item.country for item in countries.data.items if item.in_stock), None
        )
        if country is None:
            pytest.skip("No phone numbers in stock")
        initial_proxy = await _existing_proxy()
        name = f"mobilerun-number-smoke-{uuid4().hex}"
        record_property("device_name", name)
        async with cloud_client() as core:
            async with open_smoke_phone(
                core,
                hitl_gate=_approve_owned_cloud_changes,
                proxy=initial_proxy,
                name=name,
            ) as phone:
                phone_id = phone.id
                record_property("created_phone", phone_id)
                label = f"smoke-{uuid4().hex}"
                record_property("number_label", label)
                created = await numbers.Numbers().create(country=country, label=label)
                number_id = created.data.number_id
                started = time.monotonic()
                linked = False
                try:
                    record_property("created_number", number_id)
                    await cloud.wait_ready(number_id)
                    record_property("number_ready_seconds", time.monotonic() - started)
                    linked = await cloud.attach(number_id, phone)
                    assert linked
                    async with cloud_client() as client:
                        remote = await client.devices.number.retrieve(phone_id)
                        assert remote.binding and remote.binding.number_id == number_id
                        assert await cloud.detach(number_id, device_id=phone_id)
                        linked = False
                        remote = await client.devices.number.retrieve(phone_id)
                        assert remote.binding is None
                finally:
                    try:
                        if linked:
                            await cloud.detach(number_id, device_id=phone_id)
                    finally:
                        await numbers.Numbers().delete(number_id)
                await _verify_released_number(number_id)
                record_property("released_number", number_id)

                # A switch uses another existing product, never an implicit purchase.
                try:
                    replacement = await select_rotating_proxy("DE")
                except LookupError:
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
        async with cloud_client() as core:
            async with await CloudDevices(client=core).get(CLOUD_ID) as phone:
                assert phone.supports("proxy_status")
                assert isinstance(await phone.proxy_status(), ProxyStatus)
                assert await phone.screenshot_bytes()

    asyncio.run(run())


@pytest.mark.smoke_cloud
def test_list_and_existing_status(cloud_ready):
    async def run():
        async for product in list_connect_proxies():
            assert product.ref.id and product.status
        async with cloud_client() as core:
            async with await CloudDevices(client=core).get(CLOUD_ID) as phone:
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


@pytest.mark.smoke_device
def test_local_proxy_cleared(local_ready):
    async def approve_proxy(action: str, _arguments: dict[str, object]) -> bool:
        return action in {"device.set_proxy", "device.clear_proxy"}

    async def run():
        proxy = HttpProxy("127.0.0.1", 8888)
        configured = ProxyStatus(True, "http", f"{proxy.host}:{proxy.port}")
        core = LocalDevices(hitl_gate=approve_proxy)
        async with await core.get(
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
            proxy = await select_rotating_proxy("DE")
        except LookupError:
            pytest.skip("No active German residential proxy available for safe reuse")
        name = f"proxy-smoke-{uuid4().hex}"
        record_property("device_name", name)
        record_property("borrowed_proxy", proxy.id)
        async with cloud_client() as core:
            async with open_smoke_phone(
                core,
                hitl_gate=_approve_owned_cloud_changes,
                proxy=proxy,
                name=name,
            ) as device:
                device_id = device.id
                record_property("device_id", device_id)
                assert (await device.proxy_status()).connected
            await _verify_terminated(core, device_id)
            record_property("released_device", device_id)

    asyncio.run(run())
