"""Resource plans, payment handoff, and checkout ownership contracts."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest
from mobilerun_core import AsyncMobilerun

from mobilerun.clients.cloud.billing import mailboxes, numbers
from mobilerun.clients.cloud.billing.payment_flow import PaymentFlow
from mobilerun.errors import PaymentRequired
from mobilerun.models.checkout import PaymentSnapshot


def test_list_countries_uses_the_borrowed_run():
    countries = AsyncMock(return_value=NS(data=NS(items=["US"])))
    run = NS(client=NS(numbers=NS(countries=countries)))
    assert asyncio.run(numbers.list_countries(run)) == ["US"]
    countries.assert_awaited_once_with()


@pytest.mark.parametrize("family", ["numbers", "mailboxes"])
@pytest.mark.parametrize(
    "status,remaining,expected",
    [
        ("available", 3, 3),
        ("exhausted", 0, 0),
        ("not_included", 3, 0),
        ("available", None, None),
    ],
)
def test_included_available(family, status, remaining, expected):
    capacity = AsyncMock(
        return_value=NS(
            data=NS(status=status, remaining=remaining, included_remaining=99)
        )
    )
    sdk = NS(**{family: NS(capacity=capacity)})

    async def scenario():
        async with AsyncMobilerun(client=sdk) as run:
            if family == "numbers":
                assert await numbers.included_available(run, " us ") == expected
            else:
                assert await mailboxes.included_available(run) == expected

    asyncio.run(scenario())
    capacity.assert_awaited_once_with(
        **({"country": "US"} if family == "numbers" else {})
    )


def test_checkout_mode_and_callback_conflict():
    from mobilerun.errors import InvalidParameter
    from mobilerun.utils.checkout.presentation import checkout_callback

    with pytest.raises(InvalidParameter, match="on_checkout"):
        checkout_callback("print", lambda _: None)


def test_left_payment_without_url_is_error(monkeypatch):
    from mobilerun.errors import CloudError

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    adapter = PaymentFlow(
        "mailbox", "box", AsyncMock(return_value=PaymentSnapshot("failed"))
    )
    with pytest.raises(CloudError, match="payment failed"):
        asyncio.run(
            adapter.wait_for_payment(
                PaymentSnapshot("awaiting_payment"), resume=AsyncMock()
            )
        )


def test_checkout_budget_and_interactive_timeout_report_recovery_id():
    adapter = PaymentFlow("mailbox", "box", AsyncMock())
    with pytest.raises(TimeoutError, match="box.*check the dashboard"):
        asyncio.run(
            adapter.wait_for_payment(
                PaymentSnapshot("awaiting_payment"),
                resume=AsyncMock(),
                checkout_timeout=0,
            )
        )
    with pytest.raises(TimeoutError, match="box.*check the dashboard"):
        asyncio.run(
            adapter.wait_for_payment(
                PaymentSnapshot("awaiting_payment", "https://example.test"),
                on_checkout=lambda checkout: None,
                resume=AsyncMock(),
                timeout=0,
            )
        )


@pytest.mark.parametrize("resource", ["number", "proxy"])
@pytest.mark.parametrize("timeout", [False, True])
def test_cli_interactive_paid_checkout(monkeypatch, resource, timeout):
    from click.testing import CliRunner

    from mobilerun.cli.app import cli

    url = "https://example.test/pay"
    opened = []
    monkeypatch.setattr("mobilerun.cli.base.safety.can_prompt", lambda _stream: True)
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("DISPLAY", ":99")

    async def confirm(message, **kwargs):
        print(message)
        return True

    monkeypatch.setattr("mobilerun.cli.base.safety.confirm_prompt_async", confirm)
    monkeypatch.setattr("webbrowser.open", lambda value: opened.append(value))
    monkeypatch.setattr(
        asyncio, "sleep", AsyncMock(side_effect=TimeoutError if timeout else None)
    )
    if resource == "number":
        from mobilerun.cli import phone_number as number_cli

        data = NS(number_id="n1", state="awaiting_payment")
        active = NS(
            id="n1",
            state="active",
            checkout_url=None,
            phone_number="+123",
            country_code="US",
            label=None,
            device_binding=None,
        )
        pending = NS(
            **(
                vars(active)
                | {
                    "state": "awaiting_payment",
                    "checkout_url": url,
                    "phone_number": None,
                }
            )
        )
        endpoint = NS(
            create=AsyncMock(return_value=NS(data=data)),
            retrieve=AsyncMock(
                side_effect=[
                    NS(data=pending),
                    NS(data=pending),
                    NS(data=pending if timeout else active),
                ]
            ),
            delete=AsyncMock(),
        )
        client = NS(numbers=endpoint)
        client.with_options = Mock(return_value=client)
        monkeypatch.setattr(
            number_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=client)
        )
        args = ["number", "create", "--country", "US"]
        cancel = endpoint.delete
        success = "✓ Created number +123 (n1; active)"
    else:
        from mobilerun_sdk.types.connect.proxy_buy_response import ProxyBuyResponse
        from mobilerun_sdk.types.connect.proxy_retrieve_response import (
            ProxyRetrieveResponse,
        )

        from mobilerun.cli import proxy as proxy_cli

        product = dict(
            id="p1",
            name="Test proxy",
            country="US",
            type="dedicated_residential",
            createdAt="2026-01-01T00:00:00Z",
            host="example.test",
            port=1234,
            username="user",
            password="password",
        )
        endpoint = NS(
            buy=AsyncMock(
                return_value=ProxyBuyResponse(
                    **product, status="pending_payment", paymentUrl=url
                )
            ),
            retrieve=AsyncMock(),
            checkout=AsyncMock(
                return_value=NS(status="pending_payment", payment_url=url)
            ),
            cancel=AsyncMock(),
        )
        unpaid = ProxyRetrieveResponse(
            **product, status="pending_payment", paymentUrl=url
        )
        active = ProxyRetrieveResponse(**product, status="active")
        endpoint.retrieve.side_effect = [unpaid, unpaid, unpaid if timeout else active]
        client = NS(connect=NS(proxies=endpoint))
        client.with_options = Mock(return_value=client)
        monkeypatch.setattr(
            proxy_cli, "AsyncMobilerun", lambda: AsyncMobilerun(client=client)
        )
        args = ["proxy", "create", "--country", "US", "--type", "dedicated_residential"]
        cancel = endpoint.cancel
        success = "✓ Bought proxy p1 (US)"
    result = CliRunner().invoke(cli, args, input="y\n")
    assert "May be charged:" in result.output
    assert f"Complete payment: {url}" in result.output
    assert opened == [url]
    if timeout:
        assert result.exit_code != 0
        assert "check payment in the dashboard" in result.output
        assert ("n1" if resource == "number" else "p1") in result.output
        cancel.assert_not_awaited()
        assert success not in result.output
    else:
        assert result.exit_code == 0, result.output
        assert success in result.output
        endpoint.retrieve.assert_awaited()
        cancel.assert_not_awaited()
        if resource == "proxy":
            endpoint.retrieve.side_effect = [unpaid, unpaid, active]
            result = CliRunner().invoke(cli, [*args, "--yes", "--json"])
            assert result.exit_code != 0
            assert result.stdout == ""
            assert url not in result.output
            assert opened == [url]


@pytest.mark.parametrize("mode", ["print", "browser"])
def test_checkout_modes_print_and_wait(mode, monkeypatch, capsys):
    from mobilerun.utils.checkout.presentation import checkout_callback

    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
    monkeypatch.setattr("sys.platform", "darwin")
    retrieve = AsyncMock(return_value=PaymentSnapshot("active"))
    adapter = PaymentFlow("mailbox", "box", retrieve)
    asyncio.run(
        adapter.wait_for_payment(
            PaymentSnapshot("awaiting_payment", "https://example.test"),
            resume=AsyncMock(),
            on_checkout=checkout_callback(mode, None),
        )
    )
    assert "Complete payment: https://example.test" in capsys.readouterr().out
    assert opened == (["https://example.test"] if mode == "browser" else [])
    retrieve.assert_awaited_once()


def test_browser_checkout_headless_still_prints_expiry(monkeypatch, capsys):
    from mobilerun.models.checkout import Checkout
    from mobilerun.utils.checkout.presentation import browser_checkout

    opened = []
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
    browser_checkout(
        Checkout("https://example.test", datetime(2030, 1, 1), "mailbox", "box")
    )
    assert "expires 2030-01-01" in capsys.readouterr().out
    assert not opened


@pytest.mark.parametrize("family", ["mailboxes", "phone_numbers", "proxies"])
@pytest.mark.parametrize("resume", [False, True])
def test_public_checkout_returns_ready_handle_from_the_same_run(
    monkeypatch, capsys, family, resume
):
    from mobilerun_core import AsyncMobilerun as CoreRun

    import mobilerun
    from mobilerun.models import Checkout

    assert callable(getattr(mobilerun, "checkout", None)), "missing public checkout"
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    resource_id = "purchase-id"
    url = "https://checkout.example.test/pay"
    expiry = datetime(2030, 1, 1, tzinfo=timezone.utc)
    kwargs = {} if family == "mailboxes" else {"country": "US"}
    if family == "proxies":
        kwargs["type"] = "residential"
    pending = "pending_payment" if family == "proxies" else "awaiting_payment"

    def row(status, link=None, *, ready=True):
        if family == "mailboxes":
            return NS(
                data=NS(
                    id=resource_id,
                    status=status,
                    address="a@example.test" if ready else None,
                    checkout_url=link,
                    checkout_expires_at=expiry,
                )
            )
        if family == "phone_numbers":
            return NS(
                data=NS(
                    id=resource_id,
                    state=status,
                    phone_number="+15555550101" if ready else None,
                    checkout_url=link,
                    country_code="US",
                    label=None,
                    device_binding=None,
                )
            )
        return NS(
            id=resource_id,
            status=status,
            name="US proxy",
            country="us",
            type="residential",
            billing_mode=None,
            payment_url=link,
        )

    created = (
        NS(data=NS(number_id=resource_id, state=pending, checkout_url=None))
        if family == "phone_numbers"
        else row("checking" if family == "proxies" else pending, ready=False)
    )
    create = AsyncMock(return_value=created)
    retrieve = AsyncMock(
        side_effect=[
            row(pending, ready=False),
            row(pending, url, ready=False),
            row("provisioning" if family == "proxies" else "active", ready=False),
            row("active"),
        ]
    )
    delete = AsyncMock()
    endpoint = NS(
        retrieve=retrieve,
    )
    if family == "proxies":
        endpoint.buy = create
        endpoint.cancel = delete
        endpoint.checkout = AsyncMock(return_value=NS(status=pending, payment_url=url))
    else:
        endpoint.create = create
        endpoint.delete = delete
    endpoints = {
        "mailboxes": {"mailboxes": endpoint},
        "phone_numbers": {"numbers": endpoint},
        "proxies": {"connect": NS(proxies=endpoint)},
    }
    sdk = NS(**endpoints[family], close=AsyncMock())
    sdk.with_options = Mock(return_value=sdk)
    callback = Mock()
    kind = {
        "mailboxes": "mailbox",
        "phone_numbers": "phone number",
        "proxies": "Connect proxy",
    }[family]
    expected = Checkout(
        url, expiry if family == "mailboxes" else None, kind, resource_id
    )

    async def scenario():
        async with CoreRun(client=sdk) as run:
            namespace = getattr(run, family)
            ready = None
            original_connect = namespace.connect

            async def connect(rid):
                nonlocal ready
                ready = await original_connect(rid)
                return ready

            connect_spy = AsyncMock(side_effect=connect)
            monkeypatch.setattr(namespace, "connect", connect_spy)
            if resume:
                handle = await namespace.create(**kwargs)
                with pytest.raises(PaymentRequired) as caught:
                    await mobilerun.checkout(run, handle)
                assert caught.value.checkout == expected
                assert url not in str(caught.value)
                assert url not in repr(caught.value)
                result = await caught.value.wait_until_paid()
            else:
                result = await mobilerun.checkout(
                    run, namespace.create(**kwargs), on_checkout=callback
                )
                callback.assert_called_once_with(expected)
            assert result is ready
            state = result.state if family == "phone_numbers" else result.status
            assert (result.id, state) == (resource_id, "active")
            if family == "mailboxes":
                assert result.address == "a@example.test"
            elif family == "phone_numbers":
                assert result.phone_number == "+15555550101"
            assert connect_spy.await_count > 0
            assert all(
                call.args == (resource_id,) for call in connect_spy.await_args_list
            )

    asyncio.run(scenario())
    create.assert_awaited_once()
    delete.assert_not_awaited()
    assert [call.args for call in retrieve.await_args_list] == [(resource_id,)] * 4
    sdk.close.assert_not_awaited()
    assert capsys.readouterr().out == ""


def test_public_checkout_hydrates_an_included_number_without_checkout():
    from mobilerun_core import AsyncMobilerun as CoreRun

    import mobilerun

    assert callable(getattr(mobilerun, "checkout", None)), "missing public checkout"
    create = AsyncMock(return_value=NS(data=NS(number_id="n1", state="active")))
    retrieve = AsyncMock(
        return_value=NS(
            data=NS(
                id="n1",
                state="active",
                phone_number="+15555550101",
                country_code="US",
                label=None,
                device_binding=None,
            )
        )
    )
    sdk = NS(numbers=NS(create=create, retrieve=retrieve))
    sdk.with_options = Mock(return_value=sdk)

    async def scenario():
        async with CoreRun(client=sdk) as run:
            number = await mobilerun.checkout(
                run, run.phone_numbers.create(country="US")
            )
            assert number.phone_number == "+15555550101"

    asyncio.run(scenario())
    create.assert_awaited_once()
    retrieve.assert_awaited_once_with("n1")


def test_public_checkout_hydrates_an_active_mailbox_without_an_address():
    from mobilerun_core import AsyncMobilerun as CoreRun

    from mobilerun import checkout

    create = AsyncMock(return_value=NS(data=NS(id="m1", status="active", address=None)))
    retrieve = AsyncMock(
        return_value=NS(data=NS(id="m1", status="active", address="a@example.test"))
    )
    sdk = NS(mailboxes=NS(create=create, retrieve=retrieve))
    sdk.with_options = Mock(return_value=sdk)

    async def scenario():
        async with CoreRun(client=sdk) as run:
            mailbox = await checkout(run, run.mailboxes.create())
            assert mailbox.address == "a@example.test"

    asyncio.run(scenario())
    create.assert_awaited_once()
    retrieve.assert_awaited_once_with("m1")
