"""Opt-in account-resource validation and disposable purchase checks."""

import asyncio
import json
import os
import sys

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk.resources.connect.proxies import AsyncProxiesResource
from mobilerun_sdk.resources.mailboxes.mailboxes import AsyncMailboxesResource
from mobilerun_sdk.resources.numbers.numbers import AsyncNumbersResource

from mobilerun.cli.app import cli
from mobilerun.clients.cloud.resources.mailboxes import Mailboxes
from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.core.mailbox import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber
from mobilerun.core.proxy import purchase_connect_proxy
from mobilerun.errors import (
    CloudResourceNotFound,
    CloudValidationError,
    IncludedCapacityUnavailable,
    PaymentRequired,
)
from mobilerun.errors.base import InvalidParameter

pytestmark = pytest.mark.smoke_cloud


@pytest.fixture
def created_resource(monkeypatch, record_property, cloud_key):
    """Capture the response ID before checkout or readiness can fail."""
    created = []
    for cls, method, kind in (
        (AsyncMailboxesResource, "create", "mailbox"),
        (AsyncNumbersResource, "create", "number"),
        (AsyncProxiesResource, "buy", "proxy"),
    ):
        original = getattr(cls, method)

        async def capture(self, *args, _original=original, _kind=kind, **kwargs):
            response = await _original(self, *args, **kwargs)
            resource_id = (
                response.id
                if _kind == "proxy"
                else response.data.number_id if _kind == "number" else response.data.id
            )
            created.append((_kind, resource_id))
            record_property(f"created_{_kind}", resource_id)
            print(f"Created {_kind} ID: {resource_id}", file=sys.stderr, flush=True)
            return response

        monkeypatch.setattr(cls, method, capture)

    yield created

    async def cleanup():
        for kind, resource_id in reversed(created):
            try:
                async with asyncio.timeout(60):
                    if kind == "mailbox":
                        await Mailboxes().delete(resource_id)
                    elif kind == "number":
                        await Numbers().delete(resource_id)
                    else:
                        await Proxies().cancel(resource_id)
            except CloudResourceNotFound:
                pass
            print(f"Released {kind} ID: {resource_id}", flush=True)
            record_property(f"released_{kind}", resource_id)

    asyncio.run(cleanup())


def test_invalid_parameters_never_request(cloud_key, monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("Invalid input reached the network")

    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)

    async def run():
        for call in (
            Proxies().buy("Deutschland"),
            Proxies().buy("DEU"),
            Proxies().buy("de", type="invalid"),
            Numbers().capacity("usa"),
            Numbers().retrieve("  "),
            Mailboxes().retrieve(""),
        ):
            with pytest.raises(InvalidParameter):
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
    assert "Invalid country" in result.output


def test_unsupported_number_capacity_reason(cloud_key):
    async def run():
        async with asyncio.timeout(60):
            try:
                await Numbers().capacity("ZZ")
            except CloudValidationError as exc:
                assert exc.status in (400, 422)
                assert exc.server_reason
                assert os.environ["MOBILERUN_API_KEY"] not in exc.server_reason
            else:
                pytest.skip("Capacity endpoint accepts ZZ; no safe rejection found")

    asyncio.run(run())


def test_paid_mailbox_auto_lifecycle(created_resource):
    async def run():
        mailbox = CloudMailbox(ready_timeout=90, payment_timeout=30)
        async with asyncio.timeout(150):
            await mailbox
            assert (await Mailboxes().retrieve(mailbox.id)).data.id == mailbox.id

    asyncio.run(run())


def test_paid_number_included_lifecycle(created_resource):
    async def run():
        async with asyncio.timeout(150):
            countries = await Numbers().countries()
            country = next(
                (item.country for item in countries.data.items if item.in_stock), None
            )
            if country is None:
                print(
                    "Skipping included number: no number countries in stock", flush=True
                )
                pytest.skip("No number countries in stock")
            number = CloudPhoneNumber(
                country=country.lower(),
                billing_preference="included_only",
                payment_timeout=30,
            )
            try:
                await number
            except IncludedCapacityUnavailable:
                print(
                    "Skipping included number: no included number capacity", flush=True
                )
                pytest.skip("No included number capacity; no rent fallback")
            assert (await Numbers().retrieve(number.id)).data

    asyncio.run(run())


def test_paid_proxy_uppercase_country_lifecycle(created_resource):
    async def run():
        async with asyncio.timeout(150):
            try:
                product = await purchase_connect_proxy("DE", payment_timeout=30)
            except PaymentRequired as exc:
                assert exc.resource_id
            else:
                assert product.status in {"provisioning", "active"}
                assert product.country.lower() == "de"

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
