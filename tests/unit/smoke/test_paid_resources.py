"""Opt-in account-resource validation and disposable purchase checks."""

import asyncio
import json
import os

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import APIStatusError

from mobilerun.cli.app import cli
from mobilerun.clients.cloud.billing.checkout import checkout
from mobilerun.errors import (
    PaymentRequired,
)

pytestmark = pytest.mark.smoke_cloud


def test_invalid_parameters_never_request(cloud_key, monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("Invalid input reached the network")

    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)

    async def run():
        async with AsyncMobilerun() as run:
            # Proxy country is validated by the server, not core.
            for call in (
                run.phone_numbers.connect("  "),
                run.mailboxes.connect(""),
                run.proxies.connect("  "),
                run.proxies.create(country="DE", type="not-a-type"),
            ):
                with pytest.raises(ValueError):
                    await call

    asyncio.run(run())


def test_invalid_proxy_cli_never_requests(cloud_key, monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("Invalid input reached the network")

    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)
    result = CliRunner().invoke(
        cli, ["proxy", "create", "--country", "Deutschland", "--yes"]
    )
    assert result.exit_code != 0
    assert "Expected a two-letter country code" in result.output


def test_unsupported_number_capacity_reason(cloud_key):
    async def run():
        async with asyncio.timeout(60):
            async with AsyncMobilerun() as run:
                try:
                    await run.client.numbers.capacity(country="ZZ")
                except APIStatusError as exc:
                    assert exc.status_code in (400, 422)
                    assert os.environ["MOBILERUN_API_KEY"] not in str(exc)
                else:
                    pytest.skip("Capacity endpoint accepts ZZ; no safe rejection found")

    asyncio.run(run())


def test_paid_mailbox_auto_lifecycle(created_resource):
    async def run():
        async with asyncio.timeout(150):
            async with AsyncMobilerun() as run:
                mailbox = await checkout(run, run.mailboxes.create(), timeout=30)
                try:
                    assert mailbox.address
                finally:
                    try:
                        await mailbox.release()
                        created_resource.remove(("mailbox", mailbox.id))
                    finally:
                        await mailbox.aclose()

    asyncio.run(run())


def test_paid_number_included_lifecycle(created_resource):
    async def run():
        async with asyncio.timeout(150):
            async with AsyncMobilerun() as run:
                countries = await run.client.numbers.countries()
                country = next(
                    (item.country for item in countries.data.items if item.in_stock),
                    None,
                )
                if country is None:
                    pytest.skip("No number countries in stock")
                try:
                    number = await checkout(
                        run,
                        run.phone_numbers.create(
                            country=country, billing_preference="included_only"
                        ),
                        timeout=30,
                    )
                except APIStatusError as exc:
                    if (
                        exc.status_code == 409
                        and isinstance(exc.body, dict)
                        and exc.body.get("code") == "included_capacity_unavailable"
                    ):
                        pytest.skip("No included number capacity; no rent fallback")
                    raise
                try:
                    borrowed = await run.phone_numbers.connect(number.id)
                    try:
                        assert borrowed.id == number.id
                    finally:
                        await borrowed.aclose()
                finally:
                    try:
                        await number.release()
                        created_resource.remove(("number", number.id))
                    finally:
                        await number.aclose()

    asyncio.run(run())


def test_paid_proxy_uppercase_country_lifecycle(created_resource):
    async def run():
        async with asyncio.timeout(150):
            async with AsyncMobilerun() as run:
                try:
                    proxy = await checkout(
                        run,
                        run.proxies.create(country="DE", type="residential"),
                        timeout=30,
                    )
                except PaymentRequired as exc:
                    assert exc.resource_id
                else:
                    try:
                        assert proxy.id
                    finally:
                        try:
                            await proxy.release()
                            created_resource.remove(("proxy", proxy.id))
                        finally:
                            await proxy.aclose()

    asyncio.run(run())


def test_paid_cli_mailbox_lifecycle(created_resource, monkeypatch):
    # Do not open a browser or print a checkout URL in an unattended smoke run.
    monkeypatch.setattr(
        "mobilerun.utils.checkout.presentation.browser_checkout", lambda _: None
    )
    result = CliRunner().invoke(
        cli, ["mailbox", "create", "--yes", "--json", "--payment-timeout", "30"]
    )
    for kind, resource_id in created_resource:
        print(f"Created {kind} ID: {resource_id}", flush=True)
    assert result.exit_code == 0, "Mailbox CLI failed; output withheld"
    assert json.loads(result.stdout)["id"] == created_resource[0][1]
