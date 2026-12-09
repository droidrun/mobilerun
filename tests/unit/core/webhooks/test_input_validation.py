import asyncio

import pytest

from mobilerun.core.webhooks import CloudWebhooks
from mobilerun.errors.base import InvalidParameter


@pytest.mark.parametrize("method", ["get", "ping", "delete"])
def test_bad_endpoint_id_rejected_before_client(monkeypatch, method):
    def unexpected_client():
        raise AssertionError("client must not be opened")

    monkeypatch.setattr("mobilerun.core.webhooks.cloud.cloud_client", unexpected_client)
    with pytest.raises(InvalidParameter):
        asyncio.run(getattr(CloudWebhooks(), method)("not-a-uuid"))


@pytest.mark.parametrize("events", [None, "event", ["event", 1]])
def test_bad_event_types_rejected_before_client(monkeypatch, events):
    def unexpected_client():
        raise AssertionError("client must not be opened")

    monkeypatch.setattr("mobilerun.core.webhooks.cloud.cloud_client", unexpected_client)
    with pytest.raises(InvalidParameter):
        asyncio.run(CloudWebhooks().register("https://example.com", event_types=events))
