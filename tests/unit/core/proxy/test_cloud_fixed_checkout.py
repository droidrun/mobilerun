"""Cloud proxy checkout preserves the extension and its resource ownership."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mobilerun_core import ConnectProxyRef

from mobilerun.clients.cloud.billing.checkout import PaymentFlow
from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.core.proxy import CloudFixedProxy, CloudRotatingProxy, account
from mobilerun.errors.cloud import CloudAPIError, PaymentRequired
from mobilerun.models.checkout import Checkout, PaymentSnapshot
from tests.support.devices import fake_device


@pytest.fixture
def active_proxy() -> SimpleNamespace:
    return SimpleNamespace(
        id="purchased-de",
        name="German proxy",
        country="de",
        status="active",
        type="dedicated_residential",
        billing_mode=None,
    )


def test_checkout_timeout_includes_waiting_for_other_resume(
    monkeypatch: pytest.MonkeyPatch, active_proxy: SimpleNamespace
) -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release_poll = asyncio.Event()

        async def poll(timeout: float) -> SimpleNamespace:
            started.set()
            await release_poll.wait()
            return active_proxy

        checkout = Checkout(
            "https://example.test/checkout", None, "Connect proxy", "purchased-de"
        )
        payment = AsyncMock(side_effect=poll)
        buy = AsyncMock(side_effect=PaymentRequired(checkout, payment))
        monkeypatch.setattr(account.Proxies, "buy", buy)
        with pytest.raises(PaymentRequired) as caught:
            await CloudFixedProxy(country="de")

        first = asyncio.create_task(caught.value.wait_until_paid(timeout=10))
        await started.wait()
        second = asyncio.create_task(caught.value.wait_until_paid(timeout=0.01))
        try:
            done, _ = await asyncio.wait({second}, timeout=0.5)
            assert second in done, "the second caller is still waiting for the lock"
            with pytest.raises(
                TimeoutError,
                match=r"^Timed out waiting for Connect proxy purchased-de; check the dashboard\.$",
            ):
                await second
            assert not first.done()
        finally:
            release_poll.set()
            await asyncio.gather(first, second, return_exceptions=True)

        proxy = first.result()
        assert proxy.id == "purchased-de"
        assert await caught.value.wait_until_paid(timeout=0) is proxy
        assert payment.await_count == 1
        assert buy.await_count == 1

    asyncio.run(scenario())


def test_uncontended_checkout_preserves_payment_flow_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async def fetch() -> PaymentSnapshot:
            await asyncio.Event().wait()
            raise AssertionError("the fake poll must not finish")

        flow = PaymentFlow("Connect proxy", "purchased-de", fetch)
        checkout = Checkout(
            "https://example.test/checkout", None, "Connect proxy", "purchased-de"
        )
        original_error: TimeoutError | None = None

        async def poll(timeout: float) -> None:
            nonlocal original_error
            try:
                # Exercise a continuation that reports its own timeout first.
                await flow.wait_until_active(timeout=timeout / 2)
            except TimeoutError as error:
                original_error = error
                raise

        buy = AsyncMock(side_effect=PaymentRequired(checkout, poll))
        monkeypatch.setattr(account.Proxies, "buy", buy)
        with pytest.raises(PaymentRequired) as caught:
            await CloudFixedProxy(country="de")
        with pytest.raises(
            TimeoutError,
            match=r"^Timed out waiting for Connect proxy purchased-de; check the dashboard\.$",
        ) as timed_out:
            await caught.value.wait_until_paid(timeout=0.1)
        assert timed_out.value is original_error

    asyncio.run(scenario())


def test_closing_pending_proxy_releases_created_resource_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = Checkout("https://example.test/checkout", None, "proxy", "pending-id")
    buy = AsyncMock(side_effect=PaymentRequired(checkout, AsyncMock()))
    cancel = AsyncMock()
    monkeypatch.setattr(account.Proxies, "buy", buy)
    monkeypatch.setattr(account.Proxies, "cancel", cancel)

    async def scenario() -> None:
        proxy = CloudFixedProxy(country="de")
        with pytest.raises(PaymentRequired):
            await proxy
        with pytest.raises(PaymentRequired):
            await proxy
        await proxy.close()
        await proxy.close()
        buy.assert_awaited_once()
        cancel.assert_awaited_once_with("pending-id")

    asyncio.run(scenario())


def test_checkout_callback_timeout_never_buys_again_and_close_releases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = SimpleNamespace(
        buy=AsyncMock(
            return_value=SimpleNamespace(
                id="pending-id",
                status="pending_payment",
                payment_url="https://example.test/checkout",
            )
        ),
        retrieve=AsyncMock(
            return_value=SimpleNamespace(
                status="pending_payment", payment_url="https://example.test/checkout"
            )
        ),
        cancel=AsyncMock(),
    )
    context = AsyncMock()
    context.__aenter__.return_value = SimpleNamespace(
        connect=SimpleNamespace(proxies=endpoint)
    )
    monkeypatch.setattr(cloud_connection, "cloud_client", lambda *a, **kw: context)

    async def timeout_checkout(checkout: Checkout) -> None:
        raise TimeoutError("checkout timed out")

    async def scenario() -> None:
        proxy = CloudFixedProxy(country="de", on_checkout=timeout_checkout)
        for _ in range(2):
            with pytest.raises(TimeoutError):
                await proxy
        await proxy.close()
        endpoint.buy.assert_awaited_once()
        endpoint.cancel.assert_awaited_once_with("pending-id")

    asyncio.run(scenario())


def test_await_resumes_created_proxy_after_checkout_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = SimpleNamespace(
        buy=AsyncMock(
            return_value=SimpleNamespace(
                id="pending-id",
                status="pending_payment",
                payment_url="https://example.test/checkout",
            )
        ),
        retrieve=AsyncMock(
            return_value=SimpleNamespace(status="active", payment_url=None)
        ),
        cancel=AsyncMock(),
    )
    context = AsyncMock()
    context.__aenter__.return_value = SimpleNamespace(
        connect=SimpleNamespace(proxies=endpoint)
    )
    monkeypatch.setattr(cloud_connection, "cloud_client", lambda *a, **kw: context)

    async def timeout_checkout(checkout: Checkout) -> None:
        raise TimeoutError("checkout timed out")

    async def scenario() -> None:
        proxy = CloudFixedProxy(country="de", on_checkout=timeout_checkout)
        with pytest.raises(TimeoutError):
            await proxy
        assert await proxy is proxy
        assert proxy.id == "pending-id"
        await proxy.close()
        endpoint.buy.assert_awaited_once()
        endpoint.cancel.assert_awaited_once_with("pending-id")

    asyncio.run(scenario())


def test_terminal_proxy_after_checkout_timeout_is_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = SimpleNamespace(
        buy=AsyncMock(
            return_value=SimpleNamespace(
                id="pending-id",
                status="pending_payment",
                payment_url="https://example.test/checkout",
            )
        ),
        retrieve=AsyncMock(
            return_value=SimpleNamespace(status="ended", payment_url=None)
        ),
        cancel=AsyncMock(),
    )
    context = AsyncMock()
    context.__aenter__.return_value = SimpleNamespace(
        connect=SimpleNamespace(proxies=endpoint)
    )
    monkeypatch.setattr(cloud_connection, "cloud_client", lambda *a, **kw: context)

    async def timeout_checkout(checkout: Checkout) -> None:
        raise TimeoutError()

    async def scenario() -> None:
        proxy = CloudFixedProxy(country="de", on_checkout=timeout_checkout)
        with pytest.raises(TimeoutError):
            await proxy
        with pytest.raises(CloudAPIError) as error:
            await proxy
        assert error.value.code == "payment_failed"
        with pytest.raises(RuntimeError, match="ready"):
            proxy.as_device_proxy()
        await proxy.close()
        endpoint.cancel.assert_awaited_once_with("pending-id")

    asyncio.run(scenario())


def test_unpaid_proxy_id_is_available_but_device_conversion_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = Checkout("https://example.test/checkout", None, "proxy", "pending-id")
    monkeypatch.setattr(
        account.Proxies,
        "buy",
        AsyncMock(side_effect=PaymentRequired(checkout, AsyncMock())),
    )
    cancel = AsyncMock()
    monkeypatch.setattr(account.Proxies, "cancel", cancel)

    async def scenario() -> None:
        proxy = CloudFixedProxy(country="de")
        with pytest.raises(PaymentRequired):
            await proxy
        assert proxy.id == "pending-id"
        with pytest.raises(RuntimeError, match="ready"):
            proxy.as_device_proxy()
        with pytest.raises(RuntimeError, match="ready"):
            await proxy.apply()
        await proxy.close()
        cancel.assert_awaited_once_with("pending-id")

    asyncio.run(scenario())


def test_checkout_deadline_covers_final_sdk_retrieve(
    monkeypatch: pytest.MonkeyPatch, active_proxy: SimpleNamespace
) -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release_read = asyncio.Event()

        async def retrieve(proxy_id: str) -> SimpleNamespace:
            assert proxy_id == "purchased-de"
            if endpoint.retrieve.await_count == 2:
                started.set()
                await release_read.wait()
            return SimpleNamespace(**vars(active_proxy), payment_url=None)

        endpoint = SimpleNamespace(
            buy=AsyncMock(
                return_value=SimpleNamespace(
                    id="purchased-de",
                    status="pending_payment",
                    payment_url="https://example.test/checkout",
                )
            ),
            retrieve=AsyncMock(side_effect=retrieve),
            cancel=AsyncMock(),
        )
        context = AsyncMock()
        context.__aenter__.return_value = SimpleNamespace(
            connect=SimpleNamespace(proxies=endpoint)
        )
        monkeypatch.setattr(cloud_connection, "cloud_client", lambda *a, **kw: context)

        with pytest.raises(PaymentRequired) as caught:
            await CloudFixedProxy(country="de")
        first = asyncio.create_task(caught.value.wait_until_paid(timeout=0.01))
        try:
            await asyncio.wait_for(started.wait(), timeout=0.5)
            done, _ = await asyncio.wait({first}, timeout=0.5)
            assert first in done, "the final SDK read outlasted the checkout deadline"
            with pytest.raises(
                TimeoutError,
                match=r"^Timed out waiting for Connect proxy purchased-de; check the dashboard\.$",
            ):
                await first
            endpoint.cancel.assert_not_awaited()
        finally:
            release_read.set()
            await asyncio.gather(first, return_exceptions=True)

        proxy = await caught.value.wait_until_paid(timeout=1)
        assert isinstance(proxy, CloudFixedProxy)
        assert proxy.id == "purchased-de"
        assert await caught.value.wait_until_paid(timeout=0) is proxy
        await proxy.close()
        assert endpoint.buy.await_count == 1
        assert endpoint.retrieve.await_count == 4
        endpoint.cancel.assert_awaited_once_with("purchased-de")

    asyncio.run(scenario())


@pytest.mark.parametrize("proxy_type", [CloudFixedProxy, CloudRotatingProxy])
def test_checkout_resume_applies_and_releases_the_purchased_proxy(
    monkeypatch: pytest.MonkeyPatch,
    active_proxy: SimpleNamespace,
    proxy_type: type[CloudFixedProxy],
) -> None:
    checkout = Checkout("https://example.test/checkout", None, "proxy", "purchased-de")

    async def poll(timeout: float) -> SimpleNamespace:
        if timeout <= 1:
            raise TimeoutError()
        await asyncio.sleep(0)
        return active_proxy

    payment = AsyncMock(side_effect=poll)
    pending = PaymentRequired(checkout, payment)
    buy = AsyncMock(side_effect=pending)
    cancel = AsyncMock()
    set_proxy = AsyncMock()
    monkeypatch.setattr(account.Proxies, "buy", buy)
    monkeypatch.setattr(account.Proxies, "cancel", cancel)

    async def scenario() -> None:
        async with fake_device() as phone:
            monkeypatch.setattr(phone, "set_proxy", set_proxy)
            with pytest.raises(PaymentRequired) as caught:
                await proxy_type(country="de", name="german_proxy", device=phone)
            assert caught.value.checkout is checkout
            assert caught.value.__context__ is None
            assert caught.value.__cause__ is None

            with pytest.raises(TimeoutError):
                await caught.value.wait_until_paid(timeout=1)
            cancel.assert_not_awaited()

            proxy, repeated = await asyncio.gather(
                caught.value.wait_until_paid(timeout=2),
                caught.value.wait_until_paid(timeout=3),
            )
            assert isinstance(proxy, proxy_type)
            assert repeated is proxy
            assert proxy.id == "purchased-de"
            assert proxy.name == "german_proxy"
            await proxy.apply()
            await proxy.close()
            assert await caught.value.wait_until_paid(timeout=0) is proxy
            await proxy.close()

    asyncio.run(scenario())
    first, second = [call.args[0] for call in payment.await_args_list]
    assert 0 < first <= 1
    assert 1 < second <= 2
    assert buy.await_count == 1
    set_proxy.assert_awaited_once_with(ConnectProxyRef("purchased-de"), replace=False)
    cancel.assert_awaited_once_with("purchased-de")
