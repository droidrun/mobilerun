"""Resource plans, payment handoff, and checkout ownership contracts."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.resources import mailboxes, numbers, proxies
from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.clients.cloud.transport.client import AsyncMobilerun
from mobilerun.core.mailbox.cloud import CloudMailbox
from mobilerun.core.phone_number import (
    create_number,
)
from mobilerun.core.phone_number import (
    included_available as number_capacity,
)
from mobilerun.core.phone_number.cloud import CloudPhoneNumber
from mobilerun.errors import (
    IncludedCapacityUnavailable,
    PaymentRequired,
)
from mobilerun.models.checkout import PaymentSnapshot


def _plan_client(create):
    endpoint = NS(create=create)
    return NS(numbers=endpoint, mailboxes=endpoint)


def _creator(resource, client=None):
    adapter = numbers.Numbers if resource is numbers else mailboxes.Mailboxes
    return adapter(client=client).create


@pytest.mark.parametrize("resource", [numbers, mailboxes])
@pytest.mark.parametrize("value", ["included", "included_only", "rent", "future_value"])
def test_billing_preference_is_forwarded_unchanged(resource, value):
    data = NS(
        number_id="num", state="active", checkout_url=None, id="box", status="active"
    )
    create = AsyncMock(return_value=NS(data=data))
    asyncio.run(_creator(resource, _plan_client(create))(billing_preference=value))
    assert create.await_args.kwargs["billing_preference"] == value


@pytest.mark.parametrize("resource", [numbers, mailboxes])
def test_default_preference_is_omitted(resource):
    data = NS(
        number_id="num",
        state="active",
        checkout_url=None,
        id="box",
        status="active",
        address="x@example.com",
    )
    create = AsyncMock(return_value=NS(data=data))
    client = _plan_client(create)
    asyncio.run(_creator(resource, client)())
    assert "billing_preference" not in create.await_args.kwargs


@pytest.mark.parametrize("resource", [numbers, mailboxes])
@pytest.mark.parametrize("field", ["extra_body", "extra_query"])
def test_transport_override_is_forwarded(resource, field):
    data = NS(
        number_id="num", state="active", checkout_url=None, id="box", status="active"
    )
    create = AsyncMock(return_value=NS(data=data))
    override = {"billingPreference": "future_value"}
    asyncio.run(_creator(resource, _plan_client(create))(**{field: override}))
    assert create.await_args.kwargs[field] == override


@pytest.mark.parametrize("resource", [numbers, mailboxes])
def test_authorized_rent_reaches_transport_only_once(resource):
    data = NS(
        number_id="num", state="active", checkout_url=None, id="box", status="active"
    )
    create = AsyncMock(return_value=NS(data=data))
    client = _plan_client(create)

    result = asyncio.run(_creator(resource, client)(billing_preference="rent"))
    assert result.data is data
    create.assert_awaited_once_with(billing_preference="rent")


@pytest.mark.parametrize("resource", [numbers, mailboxes])
def test_included_capacity_failure_never_replays_transport(resource):
    body = {"code": "included_capacity_unavailable"}
    response = httpx.Response(
        409, json=body, request=httpx.Request("POST", "https://example.test")
    )
    create = AsyncMock(
        side_effect=APIStatusError("No included capacity", response=response, body=body)
    )
    client = _plan_client(create)
    with pytest.raises(IncludedCapacityUnavailable):
        asyncio.run(_creator(resource, client)(billing_preference="included_only"))
    create.assert_awaited_once_with(billing_preference="included_only")


def test_authorized_proxy_purchase_reaches_transport_only_once(monkeypatch):
    response = NS(id="id", status="active", payment_url=None)
    buy = AsyncMock(return_value=response)
    context = AsyncMock()
    context.__aenter__.return_value = NS(connect=NS(proxies=NS(buy=buy)))
    client = Mock(return_value=context)
    monkeypatch.setattr(cloud_connection, "cloud_client", client)

    result = asyncio.run(proxies.Proxies().buy("us"))
    assert result is response
    client.assert_called_once()
    buy.assert_awaited_once_with(country="us", type="residential")


@pytest.mark.parametrize(
    "cls,resource",
    [(CloudPhoneNumber, numbers.Numbers), (CloudMailbox, mailboxes.Mailboxes)],
)
@pytest.mark.parametrize("plan", ["included_only", "included", "rent"])
def test_core_forwards_plan(monkeypatch, cls, resource, plan):
    data = NS(
        number_id="num",
        state="active",
        checkout_url=None,
        id="box",
        status="active",
        address="x@example.com",
    )
    create = AsyncMock(return_value=NS(data=data))
    monkeypatch.setattr(resource, "create", create)
    data.device_binding = None
    data.phone_number = "+123"
    monkeypatch.setattr(resource, "retrieve", AsyncMock(return_value=NS(data=data)))

    async def run():
        if cls is CloudMailbox:
            from mobilerun.core.mailbox import create_mailbox

            return await create_mailbox(billing_preference=plan)
        return await create_number(billing_preference=plan)

    asyncio.run(run())
    assert create.await_args.kwargs["billing_preference"] == plan


@pytest.mark.parametrize(
    "cls,resource",
    [(CloudPhoneNumber, numbers.Numbers), (CloudMailbox, mailboxes.Mailboxes)],
)
@pytest.mark.parametrize(
    "status,expected", [("available", 3), ("exhausted", 0), ("not_included", 0)]
)
def test_included_available(monkeypatch, cls, resource, status, expected):
    remaining = 3 if status != "exhausted" else 0
    capacity = AsyncMock(
        return_value=NS(
            data=NS(status=status, remaining=remaining, included_remaining=99)
        )
    )
    monkeypatch.setattr(resource, "capacity", capacity)
    args = ("US",) if cls is CloudPhoneNumber else ()
    client = object()
    if cls is CloudMailbox:
        from mobilerun.core.mailbox import included_available

        assert asyncio.run(included_available(client=client)) == expected
    else:
        assert asyncio.run(number_capacity(*args, client=client)) == expected
    capacity.assert_awaited_once_with(*args)


@pytest.mark.parametrize(
    "cls,resource",
    [(CloudPhoneNumber, numbers.Numbers), (CloudMailbox, mailboxes.Mailboxes)],
)
def test_existing_resource_does_not_create(monkeypatch, cls, resource):
    data = NS(
        phone_number="+10000000000",
        device_binding=None,
        state="active",
        checkout_url=None,
        address="a@example.com",
        status="active",
    )
    retrieve = AsyncMock(return_value=NS(data=data))
    create = AsyncMock()
    monkeypatch.setattr(resource, "retrieve", retrieve)
    monkeypatch.setattr(resource, "create", create)

    async def run():
        return await cls("existing")

    asyncio.run(run())
    create.assert_not_awaited()
    retrieve.assert_awaited_once()


@pytest.mark.parametrize("kind", ["number", "mailbox"])
def test_payment_required_preserves_resource(kind):
    url = "https://checkout.example.test/pay"
    data = NS(
        number_id="id",
        id="id",
        state="awaiting_payment",
        status="awaiting_payment",
        checkout_url=url,
        checkout_expires_at=None,
    )
    create = AsyncMock(return_value=NS(data=data))
    cancel = AsyncMock()
    sdk = NS(
        numbers=NS(create=create, delete=cancel),
        mailboxes=NS(create=create, delete=cancel),
    )

    async def run():
        with pytest.raises(PaymentRequired) as caught:
            if kind == "number":
                await create_number(client=sdk)
            else:
                from mobilerun.core.mailbox import create_mailbox

                await create_mailbox(client=cast(AsyncMobilerun, sdk))
        assert caught.value.payment_url == url
        assert url not in str(caught.value)

    asyncio.run(run())
    cancel.assert_not_awaited()
    assert create.await_args is not None
    assert "keep" not in create.await_args.kwargs


def test_nonpayment_proxy_response_is_unchanged(monkeypatch):
    response = NS(id="id", status="provisioning", payment_url=None)
    endpoint = NS(buy=AsyncMock(return_value=response), cancel=AsyncMock())
    context = AsyncMock()
    context.__aenter__.return_value = NS(connect=NS(proxies=endpoint))
    monkeypatch.setattr(
        cloud_connection, "cloud_client", lambda *args, **kwargs: context
    )
    assert asyncio.run(proxies.Proxies().buy("us")) is response
    endpoint.cancel.assert_not_awaited()


def test_delayed_checkout_is_reported_without_cancel(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    expiry = datetime(2030, 1, 1, tzinfo=timezone.utc)
    endpoint = NS(
        create=AsyncMock(
            return_value=NS(
                data=NS(
                    id="box",
                    status="awaiting_payment",
                    checkout_url=None,
                    checkout_expires_at=None,
                )
            )
        ),
        retrieve=AsyncMock(
            side_effect=[
                NS(
                    data=NS(
                        status="awaiting_payment",
                        checkout_url=None,
                        checkout_expires_at=None,
                    )
                ),
                NS(
                    data=NS(
                        status="awaiting_payment",
                        checkout_url="https://example.test/pay",
                        checkout_expires_at=expiry,
                    )
                ),
            ]
        ),
        delete=AsyncMock(),
    )
    with pytest.raises(PaymentRequired) as caught:
        asyncio.run(
            mailboxes.Mailboxes(
                client=cast(AsyncMobilerun, NS(mailboxes=endpoint)),
            ).create()
        )
    assert caught.value.payment_url == "https://example.test/pay"
    assert caught.value.checkout_expires_at == expiry
    endpoint.delete.assert_not_awaited()


def test_interactive_checkout_waits_until_active(monkeypatch, capsys):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    monkeypatch.setattr("webbrowser.open", lambda url: True)
    endpoint = NS(
        create=AsyncMock(
            return_value=NS(
                data=NS(
                    id="box",
                    status="awaiting_payment",
                    checkout_url="https://example.test/pay",
                    checkout_expires_at=None,
                )
            )
        ),
        retrieve=AsyncMock(
            side_effect=[
                NS(
                    data=NS(
                        status="provisioning",
                        checkout_url=None,
                        checkout_expires_at=None,
                    )
                ),
                NS(
                    data=NS(
                        status="active", checkout_url=None, checkout_expires_at=None
                    )
                ),
            ]
        ),
        delete=AsyncMock(),
    )
    callback = AsyncMock()
    asyncio.run(
        mailboxes.Mailboxes(
            client=cast(AsyncMobilerun, NS(mailboxes=endpoint)),
        ).create(on_checkout=callback)
    )
    callback.assert_awaited_once()
    assert not capsys.readouterr().out
    endpoint.delete.assert_not_awaited()


def test_left_payment_without_url_is_error(monkeypatch):
    from mobilerun.errors import CloudError

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    adapter = PaymentFlow(
        "mailbox", "box", AsyncMock(return_value=PaymentSnapshot("failed"))
    )
    with pytest.raises(CloudError, match="without a checkout URL"):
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


def test_interrupted_activation_keeps_provisioning_resource(monkeypatch):
    monkeypatch.setattr("webbrowser.open", lambda url: True)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))
    adapter = PaymentFlow(
        "mailbox",
        "box",
        AsyncMock(return_value=PaymentSnapshot("provisioning")),
    )
    with pytest.raises(asyncio.CancelledError) as err:
        asyncio.run(
            adapter.wait_for_payment(
                PaymentSnapshot("awaiting_payment", "https://example.test"),
                on_checkout=lambda checkout: None,
                resume=AsyncMock(),
            )
        )
    assert any("mailbox box" in note for note in err.value.__notes__)


def test_proxy_checking_then_checkout(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    endpoint = NS(
        buy=AsyncMock(return_value=NS(id="p", status="checking", payment_url=None)),
        retrieve=AsyncMock(
            return_value=NS(
                status="pending_payment", payment_url="https://example.test"
            )
        ),
        cancel=AsyncMock(),
    )
    context = AsyncMock()
    context.__aenter__.return_value = NS(connect=NS(proxies=endpoint))
    monkeypatch.setattr(
        cloud_connection, "cloud_client", lambda *args, **kwargs: context
    )
    with pytest.raises(PaymentRequired) as caught:
        asyncio.run(proxies.Proxies().buy("us"))
    assert caught.value.checkout.url == "https://example.test"
    assert "https://example.test" not in str(caught.value)
    endpoint.cancel.assert_not_awaited()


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
        data = NS(number_id="n1", state="awaiting_payment", checkout_url=url)
        active = NS(
            id="n1",
            state="active",
            checkout_url=None,
            phone_number="+123",
            country_code="US",
            label=None,
            device_binding=None,
        )
        endpoint = NS(
            create=AsyncMock(return_value=NS(data=data)),
            retrieve=AsyncMock(return_value=NS(data=data if timeout else active)),
            delete=AsyncMock(),
        )
        client = NS(numbers=endpoint)
        module = cloud_connection
        args = ["number", "create", "--country", "US"]
        cancel = endpoint.delete
        success = "✓ Created number +123 (n1; active)"
    else:
        from mobilerun_sdk.types.connect.proxy_buy_response import ProxyBuyResponse
        from mobilerun_sdk.types.connect.proxy_retrieve_response import (
            ProxyRetrieveResponse,
        )

        product = dict(
            id="p1",
            name="Test proxy",
            country="US",
            type="residential",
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
            retrieve=AsyncMock(
                return_value=ProxyRetrieveResponse(
                    **product,
                    status="pending_payment" if timeout else "active",
                    paymentUrl=None,
                )
            ),
            cancel=AsyncMock(),
        )
        client = NS(connect=NS(proxies=endpoint))
        module = cloud_connection
        args = ["proxy", "create", "--country", "US"]
        cancel = endpoint.cancel
        success = "✓ Bought proxy p1 (US)"
    context = AsyncMock()
    context.__aenter__.return_value = client
    monkeypatch.setattr(module, "cloud_client", lambda *args, **kwargs: context)
    result = CliRunner().invoke(cli, args, input="y\n")
    assert "Continue?" not in result.output
    assert f"Complete payment: {url}" in result.output
    assert opened == [url]
    if timeout:
        assert result.exit_code != 0
        assert "check the dashboard" in result.output
        assert ("n1" if resource == "number" else "p1") in result.output
        cancel.assert_not_awaited()
        assert success not in result.output
    else:
        assert result.exit_code == 0, result.output
        assert success in result.output
        endpoint.retrieve.assert_awaited()
        cancel.assert_not_awaited()
        if resource == "proxy":
            import json

            result = CliRunner().invoke(
                cli, [*args, "--type", "residential", "--yes", "--json"]
            )
            assert result.exit_code == 0, result.output
            assert json.loads(result.stdout)["status"] == "active"


def test_checkout_callback_is_typed_and_library_is_silent(monkeypatch, capsys):
    from unittest.mock import Mock

    from mobilerun.models import Checkout

    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    callback = Mock()
    endpoint = NS(
        create=AsyncMock(
            return_value=NS(
                data=NS(
                    id="box",
                    status="awaiting_payment",
                    checkout_url="https://example.test/pay",
                    checkout_expires_at=None,
                )
            )
        ),
        retrieve=AsyncMock(
            return_value=NS(
                data=NS(status="active", checkout_url=None, checkout_expires_at=None)
            )
        ),
        delete=AsyncMock(),
    )
    asyncio.run(
        mailboxes.Mailboxes(
            client=cast(AsyncMobilerun, NS(mailboxes=endpoint)),
        ).create(on_checkout=callback)
    )
    callback.assert_called_once_with(
        Checkout("https://example.test/pay", None, "mailbox", "box")
    )
    assert not capsys.readouterr().out


@pytest.mark.parametrize("kind", ["mailbox", "number"])
def test_core_payment_error_resumes_to_resource(monkeypatch, kind):
    from mobilerun.models import Checkout

    module = mailboxes.Mailboxes if kind == "mailbox" else numbers.Numbers
    checkout = Checkout("https://example.test/pay", None, kind, "resource")
    monkeypatch.setattr(
        module, "create", AsyncMock(side_effect=PaymentRequired(checkout, AsyncMock()))
    )
    monkeypatch.setattr(
        module,
        "retrieve",
        AsyncMock(
            return_value=NS(
                data=NS(
                    status="active",
                    id="resource",
                    state="active",
                    address="test@example.test",
                    phone_number="+123",
                    checkout_url=None,
                    checkout_expires_at=None,
                    country_code=None,
                    label=None,
                    device_binding=None,
                )
            )
        ),
    )
    cancel = AsyncMock()
    monkeypatch.setattr(module, "delete", cancel)

    async def run():
        with pytest.raises(PaymentRequired) as caught:
            if kind == "mailbox":
                from mobilerun.core.mailbox import create_mailbox

                await create_mailbox()
            else:
                await create_number()
        assert caught.value.checkout == checkout
        resource = await caught.value.wait_until_paid()
        if kind == "mailbox":
            assert isinstance(resource, CloudMailbox)
        else:
            assert isinstance(resource, CloudPhoneNumber)
        assert resource.id == "resource"
        return resource

    asyncio.run(run())
    cancel.assert_not_awaited()


def test_resumed_timeout_reports_recovery_id():
    from mobilerun.models import Checkout

    adapter = PaymentFlow(
        "mailbox",
        "box",
        AsyncMock(return_value=PaymentSnapshot("awaiting_payment")),
    )

    async def resume(timeout):
        await adapter.wait_until_active(timeout=timeout)

    error = PaymentRequired(
        Checkout("https://example.test", None, "mailbox", "box"), resume
    )
    with pytest.raises(TimeoutError, match="box"):
        asyncio.run(error.wait_until_paid(timeout=0))


def test_slow_async_callback_times_out_with_recovery_id():
    adapter = PaymentFlow("mailbox", "box", AsyncMock())

    async def callback(checkout):
        await asyncio.Event().wait()

    with pytest.raises(TimeoutError, match="box"):
        asyncio.run(
            adapter.wait_for_payment(
                PaymentSnapshot("awaiting_payment", "https://example.test"),
                resume=AsyncMock(),
                on_checkout=callback,
                timeout=0.01,
            )
        )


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


def test_checkout_mode_and_callback_conflict():
    with pytest.raises(ValueError, match="on_checkout"):
        from mobilerun.core.mailbox import create_mailbox

        asyncio.run(create_mailbox(checkout="print", on_checkout=lambda _: None))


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


@pytest.mark.parametrize("resource", ["mailbox", "number", "proxy"])
def test_cloud_creators_reject_checkout_and_callback(resource):
    creator = {
        "mailbox": _creator(mailboxes),
        "number": _creator(numbers),
        "proxy": proxies.Proxies().buy,
    }[resource]
    params = {"country": "us"} if resource == "proxy" else {}
    with pytest.raises(ValueError, match="on_checkout"):
        asyncio.run(
            creator(
                checkout="print",
                on_checkout=lambda _: None,
                **params,
            )
        )


@pytest.mark.parametrize("async_callback", [False, True])
@pytest.mark.parametrize("kind", ["mailbox", "number"])
def test_callback_failure_preserves_resource_and_reports_recovery_id(
    kind, async_callback
):
    url = "https://example.test/pay"
    if kind == "mailbox":
        data = NS(
            id="box",
            status="awaiting_payment",
            checkout_url=url,
            checkout_expires_at=None,
        )
        resource, endpoint_name, resource_id = mailboxes, "mailboxes", "box"
    else:
        data = NS(number_id="number", state="awaiting_payment", checkout_url=url)
        resource, endpoint_name, resource_id = numbers, "numbers", "number"
    endpoint = NS(create=AsyncMock(return_value=NS(data=data)), delete=AsyncMock())
    client = cast(AsyncMobilerun, NS(**{endpoint_name: endpoint}))

    def callback(_):
        raise RuntimeError("callback failed")

    async def async_cb(_):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed") as err:
        asyncio.run(
            _creator(resource, client)(
                on_checkout=async_cb if async_callback else callback,
            )
        )
    endpoint.delete.assert_not_awaited()
    assert any(resource_id in note for note in err.value.__notes__)
