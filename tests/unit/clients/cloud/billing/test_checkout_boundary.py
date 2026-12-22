"""Offline parity at the core-run/framework checkout boundary."""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import APIStatusError

from mobilerun import checkout
from mobilerun.cli import mailbox as mailbox_cli
from mobilerun.cli import phone_number as number_cli
from mobilerun.cli import proxy as proxy_cli
from mobilerun.cli.app import cli
from mobilerun.clients.cloud.billing.numbers import included_available
from mobilerun.errors import (
    CloudError,
    InvalidParameter,
    PaymentOutcomeUnknown,
    PaymentRequired,
)
from mobilerun.models.checkout import Checkout

URL = "https://checkout.example.test/private"


def test_number_capacity_rejects_non_string_country_before_transport():
    sdk, endpoint = _sdk("numbers", None)
    endpoint.capacity = AsyncMock()

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            with pytest.raises(InvalidParameter, match="country"):
                await included_available(run, 12)

    asyncio.run(scenario())
    endpoint.capacity.assert_not_awaited()


def _number(state, *, id="n1", url=None):
    return NS(
        id=id,
        number_id=id,
        state=state,
        checkout_url=url,
        phone_number="+15555550101" if state == "active" else None,
        country_code="US",
        label=None,
        device_binding=None,
    )


def _mailbox(status, *, address=None, url=None):
    return NS(
        id="m1",
        status=status,
        address=address,
        checkout_url=url,
        checkout_expires_at=None,
    )


def _sdk(family, created, *responses):
    endpoint = NS(
        create=AsyncMock(return_value=NS(data=created)),
        retrieve=AsyncMock(side_effect=[NS(data=row) for row in responses]),
        delete=AsyncMock(),
        list=AsyncMock(),
    )
    sdk = NS(**{family: endpoint}, close=AsyncMock())
    sdk.with_options = Mock(return_value=sdk)
    return sdk, endpoint


def _failure(status, code=None):
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://example.test")
    )
    return APIStatusError(
        "private provider text", response=response, body={"code": code}
    )


@pytest.mark.parametrize("family", ["mailboxes", "numbers"])
@pytest.mark.parametrize("status", [402, 409])
def test_included_only_rejection_never_tries_paid_fallback(family, status):
    sdk, endpoint = _sdk(family, None)
    endpoint.create.side_effect = _failure(
        status, "included_capacity_unavailable" if status == 409 else None
    )
    callback = AsyncMock()

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            create = (
                run.phone_numbers.create
                if family == "numbers"
                else run.mailboxes.create
            )
            with pytest.raises(APIStatusError) as caught:
                await checkout(
                    run,
                    create(billing_preference="included_only"),
                    on_checkout=callback,
                )
            assert caught.value.status_code == status

    asyncio.run(scenario())
    assert endpoint.create.await_count == 1
    assert endpoint.create.await_args.kwargs["billing_preference"] == "included_only"
    assert "country" not in endpoint.create.await_args.kwargs
    endpoint.list.assert_not_awaited()
    endpoint.retrieve.assert_not_awaited()
    endpoint.delete.assert_not_awaited()
    callback.assert_not_awaited()
    sdk.close.assert_not_awaited()


@pytest.mark.parametrize("code", ["not_cancellable", "other"])
def test_number_release_conflict_reports_sdk_error_per_item(monkeypatch, code):
    sdk, endpoint = _sdk("numbers", None, _number("active"), _number("active", id="n2"))
    endpoint.delete.side_effect = [_failure(409, code), NS(data=NS(state="released"))]
    monkeypatch.setattr(
        number_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=sdk)
    )
    result = CliRunner().invoke(
        number_cli.number, ["release", "n1", "n2", "--yes", "--json"]
    )
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout) == [
        {
            "id": "n1",
            "status": "failed",
            "error": "APIStatusError (HTTP 409): private provider text",
        },
        {"id": "n2", "status": "released"},
    ]
    assert endpoint.delete.await_args_list == [call("n1"), call("n2")]


def test_number_create_unsupported_country_reports_rejection(monkeypatch):
    sdk, endpoint = _sdk("numbers", None)
    endpoint.create.side_effect = _failure(422, "unsupported_country")
    monkeypatch.setattr(
        number_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=sdk)
    )
    result = CliRunner().invoke(
        number_cli.number, ["create", "--country", "XX", "--yes"]
    )
    assert result.exit_code == 1
    assert "HTTP 422" in result.output
    assert "private provider text" in result.output
    endpoint.create.assert_awaited_once_with(country="XX")
    endpoint.retrieve.assert_not_awaited()


def test_noninteractive_number_create_omits_country_at_sdk(monkeypatch):
    sdk, endpoint = _sdk("numbers", _number("provisioning"), _number("active"))
    monkeypatch.setattr(
        number_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=sdk)
    )
    monkeypatch.setattr(number_cli, "is_interactive", lambda: False)
    result = CliRunner().invoke(number_cli.number, ["create", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Created number +15555550101" in result.output
    endpoint.create.assert_awaited_once_with()


@pytest.mark.parametrize("state", ["failed", "expired", "private-provider-state"])
def test_number_ambiguous_state_during_checkout_preserves_purchase(monkeypatch, state):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    pending = _number("awaiting_payment")
    sdk, endpoint = _sdk("numbers", pending, pending, _number(state))
    callback = AsyncMock()

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            expected = (
                CloudError if state in {"failed", "expired"} else PaymentOutcomeUnknown
            )
            with pytest.raises(expected) as caught:
                await checkout(run, run.phone_numbers.create(), on_checkout=callback)
            assert caught.value.resource_id == "n1"
            if state in {"failed", "expired"}:
                assert caught.value.code == "payment_failed"
            assert "private-provider-state" not in str(caught.value)

    asyncio.run(scenario())
    assert endpoint.retrieve.await_args_list == [call("n1"), call("n1")]
    callback.assert_not_awaited()
    endpoint.delete.assert_not_awaited()


def test_number_slow_post_is_outside_checkout_budget(monkeypatch):
    sdk, endpoint = _sdk(
        "numbers",
        None,
        _number("awaiting_payment", url=URL),
        _number("active"),
    )

    async def scenario():
        loop = asyncio.get_running_loop()
        clock = loop.time
        elapsed = 0
        monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)

        async def create(**kwargs):
            nonlocal elapsed
            elapsed += 10
            await asyncio.sleep(0)
            return NS(data=_number("awaiting_payment"))

        endpoint.create.side_effect = create
        async with AsyncMobilerun(client=sdk) as run:
            result = await checkout(
                run, run.phone_numbers.create(), timeout=1, on_checkout=Mock()
            )
            assert result.phone_number == "+15555550101"

    asyncio.run(scenario())
    endpoint.create.assert_awaited_once_with()


@pytest.mark.parametrize("initial", ["pending_payment", "provisioning", "active"])
def test_mailbox_hands_off_url_only_while_unpaid(initial):
    sdk, endpoint = _sdk(
        "mailboxes",
        _mailbox(initial, url=URL),
        _mailbox(
            initial if initial == "pending_payment" else "active",
            address="a@example.test",
            url=URL,
        ),
    )

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            pending = run.mailboxes.create()
            if initial == "pending_payment":
                with pytest.raises(PaymentRequired) as caught:
                    await checkout(run, pending)
                assert caught.value.checkout == Checkout(URL, None, "mailbox", "m1")
            else:
                assert (await checkout(run, pending)).address == "a@example.test"

    asyncio.run(scenario())
    endpoint.create.assert_awaited_once_with()
    endpoint.retrieve.assert_awaited_once_with("m1")


@pytest.mark.parametrize("debug", [False, True])
def test_root_cli_reports_payment_required_without_disclosing_checkout(
    monkeypatch, debug
):
    pending = _mailbox("awaiting_payment", url=URL)
    sdk, endpoint = _sdk("mailboxes", pending, pending)
    monkeypatch.setattr(
        mailbox_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=sdk)
    )
    monkeypatch.setattr("mobilerun.utils.checkout.presentation.sys.platform", "darwin")
    open_browser = Mock()
    monkeypatch.setattr("webbrowser.open", open_browser)

    args = ["mailbox", "create", "--yes", "--json"]
    result = CliRunner().invoke(cli, (["--debug"] if debug else []) + args)

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "Payment required" in result.stderr
    assert "m1" in result.stderr
    assert URL not in result.output
    assert ("Traceback" in result.stderr) is debug
    open_browser.assert_not_called()
    endpoint.create.assert_awaited_once()


def test_resume_hands_off_replacement_url_then_waits_when_unchanged():
    replacement_url = "https://checkout.example.test/replacement"
    pending = _mailbox("awaiting_payment", url=URL)
    replacement = _mailbox("awaiting_payment", url=replacement_url)
    active = _mailbox("active", address="a@example.test")
    sdk, endpoint = _sdk(
        "mailboxes",
        pending,
        pending,
        pending,
        replacement,
        replacement,
        replacement,
        active,
    )

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            with pytest.raises(PaymentRequired) as initial:
                await checkout(run, run.mailboxes.create())
            assert initial.value.payment_url == URL
            with pytest.raises(PaymentRequired) as renewed:
                await initial.value.wait_until_paid(timeout=1)
            assert renewed.value.payment_url == replacement_url
            assert renewed.value.resource_id == "m1"
            assert replacement_url not in str(renewed.value) + repr(renewed.value)
            assert (
                await renewed.value.wait_until_paid(timeout=1)
            ).address == "a@example.test"

    asyncio.run(scenario())
    endpoint.create.assert_awaited_once()
    endpoint.delete.assert_not_awaited()


def test_root_cli_reports_receipt_after_conversion_failure(monkeypatch):
    sdk, endpoint = _sdk("mailboxes", NS(id="m1"))
    monkeypatch.setattr(
        mailbox_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=sdk)
    )

    result = CliRunner().invoke(cli, ["mailbox", "create", "--yes", "--json"])

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "Created cloud resource ID: m1" in result.stderr
    endpoint.create.assert_awaited_once()


@pytest.mark.parametrize("status", ["active", "cancelling"])
@pytest.mark.parametrize("as_json", [False, True])
def test_root_cli_shows_actual_rental_status(monkeypatch, status, as_json):
    response = NS(id="p1", country="us", name="test", type="mobile", status=status)
    endpoint = NS(buy=AsyncMock(return_value=response))
    sdk = NS(connect=NS(proxies=endpoint))
    sdk.with_options = Mock(return_value=sdk)
    monkeypatch.setattr(proxy_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=sdk))
    args = ["proxy", "create", "--country", "US", "--type", "mobile", "--yes"]

    result = CliRunner().invoke(cli, args + (["--json"] if as_json else []))

    assert result.exit_code == 0, result.output
    if as_json:
        assert json.loads(result.stdout) == {
            "id": "p1",
            "status": status,
            "country": "US",
        }
    else:
        assert "p1" in result.stdout
        assert ("Bought proxy" if status == "active" else status) in result.stdout
        assert ("Bought" in result.stdout) == (status == "active")


@pytest.mark.parametrize("resume", [False, True])
def test_mailbox_payment_and_address_share_readiness_budget(monkeypatch, resume):
    unpaid = _mailbox("awaiting_payment", url=URL)
    incomplete = _mailbox("active")
    if resume:
        sdk, endpoint = _sdk(
            "mailboxes",
            unpaid,
            unpaid,
            unpaid,
            unpaid,
            incomplete,
            incomplete,
            _mailbox("active", address="too-late@example.test"),
        )
    else:
        sdk, endpoint = _sdk(
            "mailboxes",
            _mailbox("provisioning"),
            incomplete,
            _mailbox("active", address="too-late@example.test"),
        )

    async def scenario():
        loop = asyncio.get_running_loop()
        now = loop.time
        elapsed = 0.0
        monkeypatch.setattr(loop, "time", lambda: now() + elapsed)
        original_sleep = asyncio.sleep

        async def advance(_delay):
            nonlocal elapsed
            elapsed += 0.6 if resume else 1.1
            await original_sleep(0)

        monkeypatch.setattr(asyncio, "sleep", advance)
        async with AsyncMobilerun(client=sdk) as run:
            pending = run.mailboxes.create()
            if resume:
                with pytest.raises(PaymentRequired) as caught:
                    await checkout(run, pending)
                with pytest.raises(TimeoutError, match="m1.*check the dashboard"):
                    await caught.value.wait_until_paid(timeout=1)
            else:
                with pytest.raises(PaymentOutcomeUnknown, match="m1.*check payment"):
                    await checkout(run, pending, timeout=1)

    asyncio.run(scenario())
    endpoint.create.assert_awaited_once_with()
    assert endpoint.retrieve.await_args_list
    assert all(call.args == ("m1",) for call in endpoint.retrieve.await_args_list)
    endpoint.delete.assert_not_awaited()
    sdk.close.assert_not_awaited()


def test_checkout_timeout_after_charge_preserves_number_and_can_resume(monkeypatch):
    pending = _number("awaiting_payment", url=URL)
    active = _number("active")
    sdk, endpoint = _sdk("numbers", pending, pending, pending, active)
    callback = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=TimeoutError))

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            with pytest.raises(CloudError) as caught:
                await checkout(run, run.phone_numbers.create(), on_checkout=callback)
            error = caught.value
            assert error.resource_id == "n1"
            assert "check" in str(error).lower() and "unwanted" in str(error).lower()
            endpoint.delete.assert_not_awaited()
            assert (await error.wait_until_paid()).id == "n1"

    asyncio.run(scenario())
    endpoint.delete.assert_not_awaited()


def test_checkout_transport_error_preserves_number_and_can_resume():
    pending = _number("awaiting_payment", url=URL)
    sdk, endpoint = _sdk("numbers", pending, pending)
    endpoint.retrieve.side_effect = [
        httpx.ConnectError("private detail"),
        NS(data=_number("active")),
    ]

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            with pytest.raises(PaymentOutcomeUnknown) as caught:
                await checkout(run, run.phone_numbers.create())
            assert caught.value.resource_id == "n1"
            assert "private detail" not in str(caught.value)
            endpoint.delete.assert_not_awaited()
            assert (await caught.value.wait_until_paid()).id == "n1"

    asyncio.run(scenario())
    endpoint.delete.assert_not_awaited()
