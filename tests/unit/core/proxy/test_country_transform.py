"""Core normalizes friendly Connect country codes before the client call."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mobilerun.clients.cloud.resources.proxies import Proxies
from mobilerun.core.proxy import CloudFixedProxy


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
    monkeypatch.setattr(Proxies, "buy", buy)
    asyncio.run(CloudFixedProxy.create(" DE "))
    assert buy.await_args.args == ("de",)
