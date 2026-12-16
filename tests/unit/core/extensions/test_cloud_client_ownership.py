"""Cloud extensions borrow caller-owned SDK clients."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mobilerun.clients.cloud.transport import client as transport
from mobilerun.core.credentials.cloud import CloudCredentials
from mobilerun.core.mailbox import (
    included_available as mailbox_capacity,
)
from mobilerun.core.mailbox import (
    list_mailboxes,
)
from mobilerun.core.mailbox.cloud import CloudMailbox
from mobilerun.core.phone_number import CloudPhoneNumber, list_numbers
from mobilerun.core.phone_number import included_available as number_capacity
from mobilerun.core.proxy.account import purchase_connect_proxy, select_rotating_proxy
from mobilerun.core.proxy.cloud_fixed import CloudFixedProxy
from mobilerun.core.proxy.cloud_rotating import CloudRotatingProxy


@pytest.mark.parametrize(
    "kind",
    [
        CloudMailbox,
        CloudPhoneNumber,
        CloudCredentials,
        CloudFixedProxy,
        CloudRotatingProxy,
    ],
)
def test_cloud_objects_accept_borrowed_client_and_reject_connection_options(kind):
    client = MagicMock()
    args = ("example.app" if kind is CloudCredentials else "resource-id",)
    kind(*args, client=client)
    for option in ("api_key", "base_url"):
        with pytest.raises(TypeError):
            kind(*args, **{option: "not-used"})


@pytest.mark.parametrize(
    "kind",
    [
        CloudMailbox,
        CloudPhoneNumber,
        CloudCredentials,
        CloudFixedProxy,
        CloudRotatingProxy,
    ],
)
@pytest.mark.parametrize("mode", ["borrowed", "owned"])
def test_extension_connection_ownership_and_credentials(monkeypatch, kind, mode):
    sdk = MagicMock()
    sdk.close = AsyncMock()
    sdk.__aenter__ = AsyncMock(return_value=sdk)
    sdk.__aexit__ = AsyncMock()
    sdk.mailboxes.messages.list = AsyncMock(
        return_value=SimpleNamespace(items=[], next_cursor=None)
    )
    sdk.numbers.messages.list = AsyncMock(
        return_value=SimpleNamespace(
            items=[], pagination=SimpleNamespace(has_next=False)
        )
    )
    sdk.credentials.packages.list = AsyncMock(return_value=SimpleNamespace(data=[]))
    sdk.connect.proxies.retrieve = AsyncMock(
        return_value=SimpleNamespace(status="active", payment_url=None)
    )
    created = []

    def factory(**kwargs):
        created.append(kwargs)
        return sdk

    monkeypatch.setattr(transport, "_GuardedCloudClient", factory)
    monkeypatch.setattr(
        transport.LoginStore,
        "resolve_api_key",
        lambda self: "resolved-key",
    )
    monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", "https://example.invalid")

    async def run():
        kwargs = {"client": sdk} if mode == "borrowed" else {}
        extension = kind("resource-id", **kwargs)
        if kind in (CloudMailbox, CloudPhoneNumber):
            assert await extension.messages() == []
        elif kind is CloudCredentials:
            assert await extension.list() == []
        else:
            assert extension.id == "resource-id"
        await extension.close()

    asyncio.run(run())
    if mode == "borrowed":
        assert not created
        sdk.close.assert_not_awaited()
        sdk.__aexit__.assert_not_awaited()
    elif kind not in (CloudFixedProxy, CloudRotatingProxy):
        assert created == [
            {
                "api_key": "resolved-key",
                "base_url": "https://example.invalid",
            }
        ]
        if kind is CloudCredentials:
            sdk.close.assert_awaited_once()
        else:
            sdk.__aexit__.assert_awaited_once()


@pytest.mark.parametrize("kind", [CloudFixedProxy, CloudRotatingProxy])
def test_proxy_purchase_and_select_use_the_injected_client(kind):
    row = SimpleNamespace(
        id="proxy-id",
        name="test",
        country="de",
        status="active",
        type="residential" if kind is CloudRotatingProxy else "dedicated_residential",
        billing_mode=None,
        payment_url=None,
    )
    sdk = MagicMock()
    sdk.close = AsyncMock()
    sdk.connect.proxies.buy = AsyncMock(return_value=row)
    sdk.connect.proxies.cancel = AsyncMock()
    sdk.connect.proxies.list = AsyncMock(
        return_value=SimpleNamespace(
            items=[row], pagination=SimpleNamespace(has_next=False)
        )
    )

    async def run():
        product = await purchase_connect_proxy("DE", client=sdk, proxy_type=row.type)
        purchased = kind(product.ref, client=sdk)
        assert purchased.id == "proxy-id"
        await purchased.close()
        if kind is CloudRotatingProxy:
            selected = await select_rotating_proxy("DE", client=sdk)
            assert selected.ref.id == "proxy-id"

    asyncio.run(run())
    sdk.connect.proxies.buy.assert_awaited_once()
    assert sdk.connect.proxies.list.await_count == int(kind is CloudRotatingProxy)
    sdk.connect.proxies.cancel.assert_not_awaited()
    sdk.close.assert_not_awaited()


@pytest.mark.parametrize("option", ["api_key", "base_url"])
def test_account_functions_reject_removed_connection_options(option):
    async def run():
        for operation, args in (
            (list_mailboxes, ()),
            (mailbox_capacity, ()),
            (list_numbers, ()),
            (number_capacity, ("US",)),
            (select_rotating_proxy, ("US",)),
        ):
            with pytest.raises(TypeError):
                await operation(*args, **{option: "not-used"})

    asyncio.run(run())
