"""Cloud extensions borrow caller-owned SDK clients."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mobilerun.clients.cloud.transport import client as transport
from mobilerun.core.credentials.cloud import CloudCredentials
from mobilerun.core.mailbox.cloud import CloudMailbox
from mobilerun.core.phone_number.cloud import CloudPhoneNumber
from mobilerun.core.proxy.cloud_fixed import CloudFixedProxy
from mobilerun.core.proxy.cloud_rotating import CloudRotatingProxy


def test_public_cloud_client_is_sdk_type():
    from mobilerun_sdk import AsyncMobilerun

    from mobilerun import CloudClient

    assert CloudClient is AsyncMobilerun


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
    kind(client=client)
    for option in ("api_key", "base_url"):
        with pytest.raises(TypeError):
            kind(**{option: "not-used"})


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
    sdk.credentials.list = AsyncMock(
        return_value=SimpleNamespace(
            items=[], pagination=SimpleNamespace(has_next=False)
        )
    )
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
        extension = (
            kind(**kwargs)
            if kind is CloudCredentials
            else kind("resource-id", **kwargs)
        )
        if kind in (CloudMailbox, CloudPhoneNumber):
            assert await extension.messages() == []
        elif kind is CloudCredentials:
            assert await extension.list() == []
        else:
            assert (await extension._payment_state()).status == "active"
        await extension.close()

    asyncio.run(run())
    if mode == "borrowed":
        assert not created
        sdk.close.assert_not_awaited()
        sdk.__aexit__.assert_not_awaited()
    else:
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
        purchased = await kind(country="DE", client=sdk)
        assert purchased.id == "proxy-id"
        await purchased.close()
        if kind is CloudRotatingProxy:
            selected = await CloudRotatingProxy.select("DE", client=sdk)
            assert selected.id == "proxy-id"
            await selected.close()

    asyncio.run(run())
    sdk.connect.proxies.buy.assert_awaited_once()
    assert sdk.connect.proxies.list.await_count == int(kind is CloudRotatingProxy)
    sdk.connect.proxies.cancel.assert_awaited_once_with("proxy-id")
    sdk.close.assert_not_awaited()


@pytest.mark.parametrize("option", ["api_key", "base_url"])
def test_classmethods_reject_removed_connection_options(option):
    async def run():
        for operation, args in (
            (CloudMailbox.list, ()),
            (CloudMailbox.included_available, ()),
            (CloudPhoneNumber.list, ()),
            (CloudPhoneNumber.included_available, ("US",)),
            (CloudRotatingProxy.select, ("US",)),
        ):
            with pytest.raises(TypeError):
                await operation(*args, **{option: "not-used"})

    asyncio.run(run())
