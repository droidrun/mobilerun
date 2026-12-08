"""Exercise the core API against the generated SDK with an offline HTTP transport."""

import asyncio
import json
from dataclasses import replace
from uuid import UUID

import httpx
import pytest
from mobilerun_sdk import AsyncMobilerun

from mobilerun.clients.cloud.billing import operations as operation_table
from mobilerun.errors.cloud import (
    BillingRequired,
    CloudConflict,
    CloudResourceNotFound,
    CloudTimeout,
    CloudValidationError,
)
from mobilerun.models.billing import Billing

ID = str(UUID(int=7))
URL = "https://receiver.example/path?token=test-sentinel"
SIGNATURE = "test-signing-value"


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("https://host.example/" + "x" * 2048 + "sentinel", "exceeds"),
        ("http://sentinel.example/", "must start with https://"),
        ("https://sentinel.example/a b", "whitespace"),
        ("https://sentinel.example/a\x7fb", "control"),
        ("https://sentinel@host.example", "username or password"),
        ("https://host.example/#sentinel", "fragment"),
        ("https://sentinel.example:bad/", "hostname and port"),
        ("https:///sentinel", "hostname and port"),
    ],
)
def test_url_validation_reasons_never_include_input(value, reason):
    from mobilerun.core.webhooks import validate_webhook_url

    with pytest.raises(CloudValidationError) as error:
        validate_webhook_url(value)
    assert reason in str(error.value)
    assert "sentinel" not in str(error.value) and error.value.__context__ is None


def test_url_rejects_percent_encoding_that_exceeds_length_limit():
    from mobilerun.core.webhooks import validate_webhook_url

    # Each é becomes six characters; the canonical URL would be 2049 characters.
    value = "https://receiver.example/" + "é" * 337 + "ab"
    with pytest.raises(CloudValidationError) as error:
        validate_webhook_url(value)
    assert str(error.value) == "Webhook URL exceeds 2048 characters."


def test_url_accepts_canonical_length_at_limit_after_trimming_slash():
    from mobilerun.core.webhooks import validate_webhook_url

    value = "https://receiver.example/" + "é" * 337 + "a/"
    canonical = validate_webhook_url(value)
    assert canonical == "https://receiver.example/" + "%C3%A9" * 337 + "a"
    assert len(canonical) == 2048
    assert validate_webhook_url(canonical) == canonical


@pytest.fixture
def service(monkeypatch, request):
    from mobilerun.core.webhooks import CloudWebhooks, cloud

    requests = []
    clients = []
    row = dict(
        id=ID,
        url=URL,
        kind="http",
        state="ACTIVE",
        health="healthy",
        eventTypes=["workflow.step.emit"],
        signingEnabled=True,
        createdAt="now",
        updatedAt="now",
    )

    async def handler(req):
        requests.append(req)
        if req.url.path.endswith("/test"):
            if getattr(request, "param", None) == "ping-timeout":
                await asyncio.Event().wait()
            return httpx.Response(
                200,
                json={
                    "data": {
                        "success": False,
                        "statusCode": 503,
                        "error": URL + SIGNATURE,
                    }
                },
            )
        if req.method == "POST":
            return getattr(request, "param", None) or httpx.Response(
                201, json={"data": {**row, "secret": SIGNATURE}}
            )
        if req.method == "DELETE":
            return httpx.Response(204)
        if req.url.path.endswith("/webhooks"):
            page = int(req.url.params["page"])
            return httpx.Response(
                200,
                json={
                    "items": (
                        [row] if page == 2 else [{**row, "url": URL + "-different"}]
                    ),
                    "pagination": {"hasNext": page == 1},
                    "counts": {},
                },
            )
        if not req.url.path.endswith(ID):
            return httpx.Response(404, json={"message": URL + SIGNATURE})
        return httpx.Response(200, json={"data": row})

    def factory(*, billing):
        client = AsyncMobilerun(
            api_key="offline",
            base_url="https://api.example/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        clients.append(client)
        return client

    monkeypatch.setattr(cloud, "cloud_client", factory)
    return CloudWebhooks(billing="no_commerce"), requests, clients


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("service", "error_type", "code"),
    [
        pytest.param(
            httpx.Response(
                409,
                json={
                    "code": "conflict",
                    "message": "a webhook for this URL already exists",
                },
            ),
            CloudConflict,
            "request_failed",
            id="generic-conflict",
        ),
        pytest.param(
            httpx.Response(409, json={"message": URL + SIGNATURE}),
            CloudConflict,
            "request_failed",
            id="codeless-conflict",
        ),
        pytest.param(
            httpx.Response(
                409,
                json={
                    "code": "idempotency_request_in_progress",
                    "message": URL + SIGNATURE,
                },
            ),
            CloudConflict,
            "webhook_registration_in_progress",
            id="in-progress",
        ),
        pytest.param(
            httpx.Response(
                404,
                json={"code": "not_found", "message": URL + SIGNATURE},
                headers={"Idempotent-Replayed": "true"},
            ),
            CloudResourceNotFound,
            "webhook_replay_deleted",
            id="deleted-replay",
        ),
        pytest.param(
            httpx.Response(404, json={"code": "not_found", "message": URL + SIGNATURE}),
            CloudResourceNotFound,
            "request_failed",
            id="not-replayed",
        ),
        pytest.param(
            httpx.Response(
                404, text=URL + SIGNATURE, headers={"Idempotent-Replayed": "true"}
            ),
            CloudResourceNotFound,
            "request_failed",
            id="replay-without-code",
        ),
    ],
    indirect=["service"],
)
async def test_registration_classifies_http_errors_without_exposing_body(
    service, error_type, code
):
    manager, _, _ = service
    with pytest.raises(error_type) as error:
        await manager.register(URL, event_types=[])

    assert error.value.code == code
    assert error.value.__context__ is None
    assert URL not in str(error.value) and SIGNATURE not in str(error.value)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("service", "error_type", "code"),
    [
        (
            httpx.Response(409, json={"code": "idempotency_request_in_progress"}),
            CloudConflict,
            "webhook_registration_in_progress",
        ),
        (
            httpx.Response(
                404, json={"code": "not_found"}, headers={"Idempotent-Replayed": "true"}
            ),
            CloudResourceNotFound,
            "webhook_replay_deleted",
        ),
    ],
    indirect=["service"],
)
async def test_registration_error_uses_billing_table_label(
    service, monkeypatch, error_type, code
):
    key = "CloudWebhooks.register"
    operations = dict(operation_table.OPERATIONS)
    operations[key] = replace(operations[key], label="Register endpoint fixture")
    monkeypatch.setattr(operation_table, "OPERATIONS", operations)
    manager, _, _ = service
    with pytest.raises(error_type) as raised:
        await manager.register(URL, event_types=[])
    assert raised.value.code == code
    assert raised.value.operation == "Register endpoint fixture"
    assert str(raised.value).startswith("Register endpoint fixture failed")


@pytest.mark.anyio
@pytest.mark.parametrize("service", ["ping-timeout"], indirect=True)
async def test_ping_timeout_uses_billing_table_label(service, monkeypatch):
    key = "CloudWebhooks.ping"
    operations = dict(operation_table.OPERATIONS)
    operations[key] = replace(operations[key], label="Test webhook delivery fixture")
    monkeypatch.setattr(operation_table, "OPERATIONS", operations)
    monkeypatch.setenv("MOBILERUN_WEBHOOK_PING_TIMEOUT", "0.01")
    manager, _, _ = service
    with pytest.raises(CloudTimeout) as raised:
        await manager.ping(ID)
    assert raised.value.operation == "Test webhook delivery fixture"


@pytest.mark.anyio
async def test_register_lookup_delete(service, caplog):
    import logging

    from mobilerun.core.webhooks import DEFAULT_WEBHOOK_EVENT

    caplog.set_level(logging.DEBUG, logger="mobilerun_sdk")
    manager, requests, clients = service
    created = await manager.register(
        URL, event_types=[DEFAULT_WEBHOOK_EVENT], idempotency_key="stable"
    )
    assert created.id == ID and created.secret.get_secret_value() == SIGNATURE
    assert created.url.get_secret_value() == URL
    assert URL not in repr(created) and SIGNATURE not in repr(created)
    assert URL not in caplog.text and SIGNATURE not in caplog.text
    assert requests[0].headers["Idempotency-Key"] == "stable"
    assert json.loads(requests[0].content) == {
        "url": URL,
        "eventTypes": ["workflow.step.emit"],
    }
    assert (await manager.get(ID)).secret is None
    assert len(await manager.list()) == 2
    found = await manager.find_by_url(
        URL.replace("receiver.example", "RECEIVER.example:443").replace(
            "path?", "path/?"
        )
    )
    assert found and found.id == ID
    assert await manager.find_by_url(URL + "-missing") is None
    assert all("token=" not in str(req.url) for req in requests)
    await manager.delete(ID)
    assert requests[-1].method == "DELETE" and requests[-1].url.path.endswith(ID)
    assert all(client.is_closed() for client in clients)


@pytest.mark.anyio
async def test_list_uses_configured_page_size_for_every_page(service, monkeypatch):
    manager, requests, _ = service
    monkeypatch.setenv("MOBILERUN_WEBHOOK_PAGE_SIZE", "23")

    assert len(await manager.list()) == 2
    assert [request.url.params["pageSize"] for request in requests] == ["23", "23"]


@pytest.mark.anyio
async def test_webhook_operation_checks_billing_before_sdk(service, monkeypatch):
    manager, requests, clients = service
    operations = dict(operation_table.OPERATIONS)
    operations["CloudWebhooks.get"] = replace(
        operations["CloudWebhooks.get"], minimum=Billing.PAID
    )
    monkeypatch.setattr(operation_table, "OPERATIONS", operations)

    with pytest.raises(BillingRequired):
        await manager.get(ID)

    assert not requests
    assert not clients


@pytest.mark.anyio
async def test_invalid_inputs_and_error_privacy(service):
    manager, requests, _ = service
    for bad in [
        URL.replace("https:", "http:"),
        URL + "#fragment",
        "https://a:b@example.com",
        "not-a-url",
    ]:
        with pytest.raises(CloudValidationError) as error:
            await manager.register(bad, event_types=[])
        assert bad not in str(error.value)
    with pytest.raises(CloudValidationError):
        await manager.delete(URL)
    assert not requests
    with pytest.raises(CloudResourceNotFound) as error:
        await manager.get(str(UUID(int=8)))
    assert error.value.__context__ is None
    assert URL not in repr(error.value) and SIGNATURE not in repr(error.value)


@pytest.mark.anyio
async def test_ping_uses_signed_backend_test_and_drops_receiver_error(service):
    manager, requests, clients = service
    with pytest.raises(CloudValidationError):
        await manager.ping(URL)
    assert not requests
    assert await manager.ping(ID) == (False, 503)
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", f"/v1/webhooks/{ID}/test")
    ]
    assert all(c.is_closed() for c in clients)
