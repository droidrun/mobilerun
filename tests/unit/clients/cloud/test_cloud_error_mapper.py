"""Cloud error mapper wire contracts."""

import httpx
import pytest
from mobilerun_sdk import APIStatusError

from mobilerun.clients.cloud.transport.error_mapper import CloudErrorMapper
from mobilerun.errors import CloudConflict, CloudResourceNotFound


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
