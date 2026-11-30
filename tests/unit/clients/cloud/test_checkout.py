"""Resource plans, payment handoff, and checkout ownership contracts."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud import client as cloud_connection
from mobilerun.clients.cloud import mailboxes, numbers, proxies
from mobilerun.clients.cloud.client import AsyncMobilerun
from mobilerun.clients.cloud.payments import PaymentFlow
from mobilerun.core.mailbox.cloud import CloudMailbox
from mobilerun.core.phone_number.cloud import CloudPhoneNumber
from mobilerun.errors import (
    BillingRequired,
    IncludedCapacityUnavailable,
    PaymentRequired,
)
from mobilerun.errors.cloud import BillingError
from mobilerun.models.billing import Billing
from mobilerun.models.checkout import PaymentSnapshot
from mobilerun.utils.billing.retry import with_billing_retry


def _plan_client(create):
    endpoint = NS(create=create)
    return NS(numbers=endpoint, mailboxes=endpoint)


def _creator(resource, billing, client=None):
    adapter = numbers.Numbers if resource is numbers else mailboxes.Mailboxes
    return adapter(billing=billing, client=client).create


@pytest.mark.parametrize("resource", [numbers, mailboxes])
@pytest.mark.parametrize(
    "billing,plan,expected",
    [
        ("included", None, "included_only"),
        ("paid", None, "included"),
        ("included", "auto", "included_only"),
        ("paid", "auto", "included"),
        ("included", "included", "included_only"),
        ("paid", "included", "included_only"),
        ("paid", "rent", "rent"),
    ],
)
def test_create_preference(resource, billing, plan, expected):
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
    kwargs = {} if plan is None else {"plan": plan}
    asyncio.run(_creator(resource, billing, client)(**kwargs))
    assert create.await_args.kwargs["billing_preference"] == expected


@pytest.mark.parametrize("resource", [numbers, mailboxes])
@pytest.mark.parametrize("billing", ["included", "no_commerce"])
def test_rent_requires_paid(resource, billing):
    create = AsyncMock()
    client = _plan_client(create)
    with pytest.raises(BillingRequired) as exc:
        asyncio.run(_creator(resource, billing, client)(plan="rent"))
    assert (exc.value.needed, exc.value.given) == (Billing.PAID, Billing(billing))
    create.assert_not_awaited()


@pytest.mark.parametrize("resource", [numbers, mailboxes])
def test_authorized_rent_reaches_transport_only_once(resource):
    data = NS(
        number_id="num", state="active", checkout_url=None, id="box", status="active"
    )
    create = AsyncMock(return_value=NS(data=data))
    client = _plan_client(create)

    async def confirm(error):
        assert error.needed is Billing.PAID
        create.assert_not_called()
        return True

    result, mode = asyncio.run(
        with_billing_retry(
            lambda billing: _creator(resource, billing, client)(plan="rent"),
            Billing.INCLUDED,
            prompt=confirm,
            is_interactive=lambda: True,
        )
    )
    assert result.data is data
    assert mode is Billing.PAID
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
        asyncio.run(
            with_billing_retry(
                lambda billing: _creator(resource, billing, client)(plan="auto"),
                Billing.INCLUDED,
                yes=True,
            )
        )
    create.assert_awaited_once_with(billing_preference="included_only")


def test_authorized_proxy_purchase_reaches_transport_only_once(monkeypatch):
    response = NS(id="id", status="active", payment_url=None)
    buy = AsyncMock(return_value=response)
    context = AsyncMock()
    context.__aenter__.return_value = NS(connect=NS(proxies=NS(buy=buy)))
    client = Mock(return_value=context)
    monkeypatch.setattr(cloud_connection, "cloud_client", client)

    async def confirm(error):
        assert error.needed is Billing.PAID
        client.assert_not_called()
        buy.assert_not_called()
        return True

    result = asyncio.run(
        with_billing_retry(
            lambda billing: proxies.Proxies(billing=billing).buy("US"),
            Billing.INCLUDED,
            prompt=confirm,
            is_interactive=lambda: True,
        )
    )
    assert result == (response, Billing.PAID)
    client.assert_called_once()
    buy.assert_awaited_once_with(country="US", type="residential")


@pytest.mark.parametrize("resource", [numbers, mailboxes])
def test_invalid_plan_rejected_before_sdk(resource):
    create = AsyncMock()
    client = _plan_client(create)
    with pytest.raises(ValueError):
        asyncio.run(_creator(resource, "paid", client)(plan="invalid"))
    create.assert_not_awaited()


@pytest.mark.parametrize("resource", [numbers, mailboxes])
@pytest.mark.parametrize("field", ["extra_body", "extra_query"])
def test_billing_preference_cannot_be_smuggled(resource, field):
    create = AsyncMock()
    client = _plan_client(create)
    with pytest.raises(BillingError) as exc:
        asyncio.run(
            _creator(resource, "paid", client)(
                plan="rent",
                **{field: {"billing_preference": "included"}},
            )
        )
    assert exc.value.code == "billing_override"
    create.assert_not_awaited()


@pytest.mark.parametrize(
    "cls,resource",
    [(CloudPhoneNumber, numbers.Numbers), (CloudMailbox, mailboxes.Mailboxes)],
)
@pytest.mark.parametrize("plan", ["auto", "included", "rent"])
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

    async def run():
        return await cls(billing="paid", plan=plan)

    asyncio.run(run())
    assert create.await_args.kwargs["plan"] == plan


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
    assert (
        asyncio.run(cls.included_available(*args, billing="no_commerce", client=client))
        == expected
    )
    capacity.assert_awaited_once_with(*args)


def test_resource_plan_public_export():
    from mobilerun.models import ResourcePlan

    assert [p.value for p in ResourcePlan] == ["auto", "included", "rent"]


@pytest.mark.parametrize("cls", [CloudPhoneNumber, CloudMailbox])
def test_constructor_rejects_invalid_plan_eagerly(cls):
    with pytest.raises(ValueError):
        cls(billing="paid", plan="invalid")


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
        return await cls("existing", billing="included", plan="rent")

    asyncio.run(run())
    create.assert_not_awaited()
    retrieve.assert_awaited_once()


@pytest.mark.parametrize("kind", ["number", "mailbox"])
@pytest.mark.parametrize("keep", [False, True])
def test_payment_required_preserves_resource(kind, keep):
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
                await CloudPhoneNumber(client=sdk, billing=Billing.PAID, keep=keep)
            else:
                await CloudMailbox(
                    client=cast(AsyncMobilerun, sdk), billing=Billing.PAID, keep=keep
                )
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
    assert asyncio.run(proxies.Proxies(billing=Billing.PAID).buy("US")) is response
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
                billing=Billing.PAID,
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
            billing=Billing.PAID,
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
        asyncio.run(proxies.Proxies(billing=Billing.PAID).buy("US"))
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
    monkeypatch.setattr("mobilerun.cli.base.billing.can_prompt", lambda _stream: True)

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
        active = NS(state="active", checkout_url=None, phone_number="+123")
        endpoint = NS(
            create=AsyncMock(return_value=NS(data=data)),
            retrieve=AsyncMock(return_value=NS(data=data if timeout else active)),
            delete=AsyncMock(),
        )
        client = NS(numbers=endpoint)
        module = cloud_connection
        args = ["number", "create", "--country", "US", "--billing", "paid"]
        cancel = endpoint.delete
        success = "✓ Created number +123 (n1; active)"
    else:
        product = dict(
            id="p1",
            name="Test proxy",
            country="US",
            type="residential",
            billing_mode=None,
        )
        endpoint = NS(
            buy=AsyncMock(
                return_value=NS(**product, status="pending_payment", payment_url=url)
            ),
            retrieve=AsyncMock(
                return_value=NS(
                    **product,
                    status="pending_payment" if timeout else "active",
                    payment_url=None,
                )
            ),
            cancel=AsyncMock(),
        )
        client = NS(connect=NS(proxies=endpoint))
        module = cloud_connection
        args = ["proxy", "buy", "--country", "US", "--billing", "paid"]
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
            billing=Billing.PAID,
        ).create(on_checkout=callback)
    )
    callback.assert_called_once_with(
        Checkout("https://example.test/pay", None, "mailbox", "box")
    )
    assert not capsys.readouterr().out


@pytest.mark.parametrize("kind", ["mailbox", "number"])
def test_core_payment_error_resumes_to_resource(monkeypatch, kind):
    from mobilerun.core.mailbox import CloudMailbox
    from mobilerun.core.phone_number import CloudPhoneNumber
    from mobilerun.models import Checkout

    module = mailboxes.Mailboxes if kind == "mailbox" else numbers.Numbers
    resource_type = CloudMailbox if kind == "mailbox" else CloudPhoneNumber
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
                    state="active",
                    address="test@example.test",
                    phone_number="+123",
                    checkout_url=None,
                    checkout_expires_at=None,
                )
            )
        ),
    )
    cancel = AsyncMock()
    monkeypatch.setattr(module, "delete", cancel)

    async def run():
        with pytest.raises(PaymentRequired) as caught:
            await resource_type(billing="paid")
        assert caught.value.checkout == checkout
        resource = await caught.value.wait_until_paid()
        assert isinstance(resource, resource_type)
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
        CloudMailbox(checkout="print", on_checkout=lambda _: None)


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
        "mailbox": _creator(mailboxes, Billing.PAID),
        "number": _creator(numbers, Billing.PAID),
        "proxy": proxies.Proxies(billing=Billing.PAID).buy,
    }[resource]
    params = {"country": "US"} if resource == "proxy" else {}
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
            _creator(resource, Billing.PAID, client)(
                on_checkout=async_cb if async_callback else callback,
            )
        )
    endpoint.delete.assert_not_awaited()
    assert any(resource_id in note for note in err.value.__notes__)
