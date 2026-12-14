"""Core normalizes friendly Connect country codes before the client call."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mobilerun.core.proxy import account


def test_purchase_normalizes_country(monkeypatch):
    row = SimpleNamespace(
        id="id",
        name="proxy",
        country="de",
        status="active",
        type="residential",
        billing_mode=None,
    )
    buy = AsyncMock(return_value=row)
    monkeypatch.setattr(account, "Proxies", lambda **kwargs: SimpleNamespace(buy=buy))
    asyncio.run(account.purchase_connect_proxy(" DE "))
    assert buy.await_args.args == ("de",)
