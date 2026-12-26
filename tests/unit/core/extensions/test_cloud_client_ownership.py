"""Proxy selection borrows caller-owned SDK clients."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from mobilerun.core.proxy import select_rotating_proxy


def test_rotating_proxy_select_uses_the_injected_client():
    row = SimpleNamespace(
        id="proxy-id",
        name="test",
        country="de",
        status="active",
        type="residential",
        billing_mode=None,
        payment_url=None,
    )
    sdk = MagicMock()
    sdk.close = AsyncMock()
    sdk.connect.proxies.list = AsyncMock(
        return_value=SimpleNamespace(
            items=[row], pagination=SimpleNamespace(has_next=False)
        )
    )

    async def run():
        selected = await select_rotating_proxy("DE", client=sdk)
        assert selected.id == "proxy-id"

    asyncio.run(run())
    sdk.connect.proxies.list.assert_awaited_once()
    sdk.close.assert_not_awaited()


@pytest.mark.parametrize("option", ["api_key", "base_url"])
def test_select_rejects_removed_connection_options(option):
    async def run():
        with pytest.raises(TypeError):
            await select_rotating_proxy("US", **{option: "not-used"})

    asyncio.run(run())
