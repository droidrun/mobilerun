"""Offline contracts for API-key validation."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from mobilerun.clients.cloud.resources import api_keys
from mobilerun.clients.cloud.transport import client


def test_api_key_validation_uses_the_explicit_key_v1_path_and_call_timeout(monkeypatch):
    endpoint = AsyncMock()

    def connect(key, base_url):
        assert (key, base_url) == ("fake-key", "https://example.invalid/api/v1")
        return nullcontext(NS(devices=NS(list=endpoint)))

    monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", "https://example.invalid/api/")
    monkeypatch.setenv("MOBILERUN_CLOUD_API_TIMEOUT", "1.25")
    monkeypatch.setattr(client, "cloud_client", connect)
    asyncio.run(api_keys.ApiKeys(api_key="fake-key").validate())
    endpoint.assert_awaited_once_with(page_size=1, timeout=1.25)
