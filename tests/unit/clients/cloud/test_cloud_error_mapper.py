"""Cloud error mapper wire contracts."""

import asyncio

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.errors import CloudConflict, CloudResourceNotFound
from mobilerun.errors.base import InvalidParameter


def test_vault_rejects_bad_field_without_leaking_it() -> None:
    from mobilerun.clients.cloud.resources.secrets import Vault

    with pytest.raises(InvalidParameter) as error:
        asyncio.run(Vault().save("package", "name", {"SECRET": None}))
    assert "SECRET" not in str(error.value)


def test_validation_reason_formats_structured_fields() -> None:
    body = {
        "detail": "validation failed",
        "errors": [
            {"loc": ["body", "country"], "msg": "invalid country", "input": "SECRET"}
        ],
    }
    response = httpx.Response(422, request=httpx.Request("POST", "https://sdk.test"))
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body=body), "Proxies.buy"
    )
    assert "validation failed" in str(error)
    assert "body.country" in str(error)
    assert error.server_reason == "validation failed; body.country: invalid country"
    assert "SECRET" not in str(error)
    assert "validation failed" not in repr(error)


def test_validation_reason_strips_terminal_control_characters() -> None:
    response = httpx.Response(422, request=httpx.Request("POST", "https://sdk.test"))
    body = {
        "detail": "bad\x1b[31m input\nretry",
        "errors": [{"loc": ["body", "name"], "msg": "invalid\x00value"}],
    }
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body=body), "Proxies.buy"
    )
    assert error.server_reason == "bad input retry; body.name: invalid value"


def test_validation_reason_omits_malformed_location() -> None:
    response = httpx.Response(422, request=httpx.Request("POST", "https://sdk.test"))
    body = {"errors": [{"loc": ["body", {"value": "SECRET"}], "msg": "invalid"}]}
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body=body), "Proxies.buy"
    )
    assert error.server_reason == "invalid"
    assert "SECRET" not in str(error)


def test_number_capacity_top_level_message_is_sanitized() -> None:
    body = {
        "code": "unsupported_country",
        "message": "The requested country is not available",
        "traceId": "trace",
    }
    response = httpx.Response(422, request=httpx.Request("GET", "https://sdk.test"))
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body=body), "Numbers.capacity"
    )
    assert error.server_reason == "The requested country is not available"


def test_stop_task_uses_fixed_label() -> None:
    response = httpx.Response(500, request=httpx.Request("POST", "https://sdk.test"))
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body=None), "Tasks.stop"
    )
    assert "Stop cloud task" in str(error)


@pytest.mark.parametrize(
    "body", [{"detail": 1}, {"errors": "bad"}, {"errors": [{"loc": {}, "msg": None}]}]
)
def test_malformed_validation_reason_uses_generic_message(body) -> None:
    response = httpx.Response(400, request=httpx.Request("POST", "https://sdk.test"))
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body=body), "Proxies.buy"
    )
    assert (
        "Check the supplied parameters" in str(error)
        or error.server_reason == "invalid value"
    )


def test_long_validation_reason_is_bounded() -> None:
    response = httpx.Response(400, request=httpx.Request("POST", "https://sdk.test"))
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body={"detail": "x" * 500}),
        "Proxies.buy",
    )
    assert error.server_reason == "x" * 299 + "…"


def test_validation_reason_exactly_300_characters_is_not_truncated() -> None:
    response = httpx.Response(400, request=httpx.Request("POST", "https://sdk.test"))
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body={"detail": "x" * 300}),
        "Proxies.buy",
    )
    assert error.server_reason == "x" * 300


def test_permission_denied_hint_does_not_assume_key_management_location() -> None:
    from mobilerun.errors.cloud import CloudPermissionDenied

    message = str(CloudPermissionDenied(status=403))
    assert "Run `mobilerun account login` again and grant the permission" in message
    assert "MOBILERUN_API_KEY" in message


def test_number_messages_failure_retains_operation_label() -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from mobilerun.clients.cloud.resources.numbers import Numbers

    response = httpx.Response(500, request=httpx.Request("GET", "https://sdk.test"))
    endpoint = AsyncMock(
        side_effect=APIStatusError("ignored", response=response, body=None)
    )
    sdk = SimpleNamespace(
        numbers=SimpleNamespace(messages=SimpleNamespace(list=endpoint))
    )
    with pytest.raises(Exception) as caught:
        asyncio.run(Numbers(client=sdk).messages("number-id"))
    assert "List SMS messages failed (HTTP 500)" in str(caught.value)


def test_server_error_does_not_render_reason() -> None:
    response = httpx.Response(500, request=httpx.Request("POST", "https://sdk.test"))
    error = CloudErrorMapper.from_exception(
        APIStatusError("ignored", response=response, body={"detail": "secret payload"}),
        "Numbers.messages",
    )
    assert "secret payload" not in str(error)
    assert "List SMS messages" in str(error)


@pytest.mark.parametrize(
    ("status", "body", "replayed", "error_type", "code"),
    [
        (
            409,
            {"code": "idempotency_request_in_progress", "message": "private URL"},
            False,
            CloudConflict,
            "webhook_registration_in_progress",
        ),
        (
            404,
            {"code": "not_found", "message": "private URL"},
            True,
            CloudResourceNotFound,
            "webhook_replay_deleted",
        ),
        (
            404,
            {"code": "not_found", "message": "private URL"},
            False,
            CloudResourceNotFound,
            "request_failed",
        ),
        (404, None, True, CloudResourceNotFound, "request_failed"),
    ],
    ids=["in-progress", "deleted-replay", "not-replayed", "uncoded-replay"],
)
def test_webhook_registration_classifies_known_wire_errors(
    status: int,
    body: dict[str, str] | None,
    replayed: bool,
    error_type: type[CloudConflict | CloudResourceNotFound],
    code: str,
) -> None:
    response = httpx.Response(
        status,
        headers={"Idempotent-Replayed": "true"} if replayed else {},
        request=httpx.Request("POST", "https://sdk.test/v1/webhooks"),
    )
    error = CloudErrorMapper.from_exception(
        APIStatusError(str(body), response=response, body=body),
        "CloudWebhooks.register",
    )
    assert type(error) is error_type
    assert error.code == code
    assert "private URL" not in str(error)
