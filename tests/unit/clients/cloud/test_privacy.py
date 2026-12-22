"""Diagnostics and ownership at the framework's shared SDK boundary."""

import asyncio
import logging

import httpx
import pytest
from mobilerun_core import AsyncMobilerun as CoreRun
from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.transport import client as cloud_connection


@pytest.mark.xfail(
    strict=True,
    reason="mobilerun-sdk logs Authorization at DEBUG; redaction belongs in the SDK",
)
def test_borrowed_client_is_guarded_without_being_closed(caplog):
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    sdk = AsyncMobilerun(
        api_key="default-key-canary",
        base_url="https://example.test",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        ),
    )

    async def run():
        async with cloud_connection.use_cloud_client(sdk, None, None) as borrowed:
            await borrowed.devices.number.retrieve(
                "id", extra_headers={"Authorization": "Bearer borrowed-canary"}
            )
        assert not sdk.is_closed()
        await sdk.close()

    asyncio.run(run())
    assert "borrowed-canary" not in caplog.text
    assert "default-key-canary" not in caplog.text


@pytest.mark.xfail(
    strict=True,
    reason="mobilerun-sdk logs Authorization at DEBUG; redaction belongs in the SDK",
)
def test_core_session_borrows_and_guards_the_same_sdk(caplog):
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    seen = []

    def respond(request):
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            sdk = AsyncMobilerun(
                api_key="session-key-canary",
                base_url="https://example.test",
                http_client=http,
            )
            async with cloud_connection.core_session(client=sdk) as run:
                assert isinstance(run, CoreRun) and run.client is sdk
                await run.client.webhooks.list(
                    extra_headers={"Authorization": "Bearer session-explicit-canary"}
                )
            assert not sdk.is_closed()

    asyncio.run(scenario())
    assert seen == ["Bearer session-explicit-canary"]
    for canary in ("session-key-canary", "session-explicit-canary"):
        assert canary not in caplog.text
        assert all(canary not in repr(record.__dict__) for record in caplog.records)


@pytest.mark.xfail(
    strict=True,
    reason="mobilerun-sdk logs Authorization at DEBUG; redaction belongs in the SDK",
)
def test_factory_client_hides_explicit_authorization_for_all_resources(
    monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk._base_client")
    original = httpx.AsyncClient.__init__
    seen = []

    def respond(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={})

    def init(client, *args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        original(client, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)

    async def run():
        async with cloud_connection.cloud_client(
            "default-key-canary", "https://example.test"
        ) as sdk:
            await sdk.webhooks.list(
                extra_headers={"Authorization": "Bearer explicit-canary"}
            )
            await sdk.devices.number.retrieve("id")

    asyncio.run(run())
    assert seen == ["Bearer explicit-canary", "Bearer default-key-canary"]
    assert "explicit-canary" not in caplog.text
    assert "default-key-canary" not in caplog.text
