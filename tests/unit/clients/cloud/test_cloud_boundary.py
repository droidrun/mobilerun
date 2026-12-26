"""Offline wire-format and cloud error boundary contracts."""

import ast
import asyncio
import json
import traceback
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncMobilerun,
)

from mobilerun.clients.cloud.resources import (
    mailboxes,
    numbers,
    proxies,
    secrets,
    tasks,
)
from mobilerun.clients.cloud.transport import client as cloud_connection
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.core.workspace import Workspace
from mobilerun.errors import (
    CloudAPIError,
    CloudAuthenticationError,
    CloudConflict,
    CloudConnectionError,
    CloudPermissionDenied,
    CloudRateLimited,
    CloudResourceNotFound,
    CloudServiceUnavailable,
    CloudTimeout,
    CloudValidationError,
)
from mobilerun.errors.cloud import (
    CloudTaskCredentialInvalid,
    CloudTaskCredentialServiceUnavailable,
)
from mobilerun.errors.credentials import CredentialFormatError, CredentialReadError
from tests.support.paths import REPO_ROOT


def test_task_api_owned_values_reach_sdk():
    run = AsyncMock(return_value=object())
    sdk = NS(tasks=NS(run=run))
    asyncio.run(
        tasks.Tasks(client=sdk).run(
            device_id="device",
            task="hello",
            execution_timeout=3000,
            humanize=True,
            reasoning=False,
            vpn_country="NEW",
        )
    )
    assert run.await_args.kwargs["execution_timeout"] == 3000
    assert run.await_args.kwargs["vpn_country"] == "NEW"
    assert run.await_args.kwargs["reasoning"] is False
    assert run.await_args.kwargs["humanize"] is True


def test_removed_task_option_rejected_before_submission():
    from mobilerun.errors.base import InvalidParameter

    run = AsyncMock()
    with pytest.raises(InvalidParameter):
        asyncio.run(
            tasks.Tasks(client=NS(tasks=NS(run=run))).run(
                device_id="device", task="hello", stealth=False
            )
        )
    run.assert_not_awaited()


def test_proxy_api_owned_values_reach_sdk():
    buy = AsyncMock(return_value=NS(id="id", status="active", payment_url=None))
    sdk = NS(connect=NS(proxies=NS(buy=buy)))
    asyncio.run(proxies.Proxies(client=sdk).buy("NEW", type="future"))
    buy.assert_awaited_once_with(country="NEW", type="future")


@pytest.mark.parametrize("adapter", [numbers.Numbers, mailboxes.Mailboxes])
@pytest.mark.parametrize(
    "plan",
    [
        None,
        "included",
        "included_only",
        "rent",
        "future_value",
    ],
)
def test_plan_serialized_on_wire(adapter, plan):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(400, json={"message": "test rejection"})

    async def run():
        async with AsyncMobilerun(
            api_key="test",
            base_url="https://example.test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        ) as client:
            with pytest.raises(CloudAPIError):
                await adapter(client=client).create(billing_preference=plan)

    asyncio.run(run())
    if plan is None:
        assert "billingPreference" not in bodies[0]
    else:
        assert bodies[0]["billingPreference"] == plan


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, CloudAuthenticationError),
        (403, CloudPermissionDenied),
        (404, CloudResourceNotFound),
        (409, CloudConflict),
        (400, CloudValidationError),
        (422, CloudValidationError),
        (429, CloudRateLimited),
        (500, CloudServiceUnavailable),
        (503, CloudServiceUnavailable),
    ],
)
@pytest.mark.parametrize("boundary", ["number", "mailbox", "vault", "task", "app"])
def test_sdk_errors_are_typed_and_detached(status, expected, boundary, monkeypatch):
    response = httpx.Response(
        status,
        headers={"x-request-id": "req-safe"},
        request=httpx.Request("GET", "https://private.test/signed?token=secret"),
    )
    error = APIStatusError(
        "secret request body", response=response, body={"password": "secret"}
    )
    endpoint = AsyncMock(side_effect=error)
    if boundary == "number":
        coroutine = numbers.Numbers(client=NS(numbers=NS(retrieve=endpoint))).retrieve(
            "id"
        )
    elif boundary == "mailbox":
        coroutine = mailboxes.Mailboxes(
            client=NS(mailboxes=NS(retrieve=endpoint))
        ).retrieve("id")
    elif boundary == "vault":
        coroutine = secrets.Vault(
            client=NS(credentials=NS(packages=NS(list=endpoint)))
        ).list_package("package")
    elif boundary == "task":
        coroutine = tasks.Tasks(client=NS(tasks=NS(get_status=endpoint))).status("id")
    else:
        from contextlib import nullcontext

        monkeypatch.setattr(
            cloud_connection,
            "cloud_client",
            lambda *a, **kw: nullcontext(NS(apps=NS(retrieve=endpoint))),
        )
        coroutine = Workspace().get_app("id")
    with pytest.raises(expected) as raised:
        asyncio.run(coroutine)
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert f"HTTP {status}" in str(raised.value)
    rendered = "".join(traceback.format_exception(raised.value))
    assert "req-safe" not in rendered and "secret request body" not in rendered
    assert "private.test" not in rendered


@pytest.mark.parametrize(
    "status,code,expected",
    [
        (422, "credential_reference_invalid", CloudTaskCredentialInvalid),
        (503, "credential_service_unavailable", CloudTaskCredentialServiceUnavailable),
    ],
)
def test_task_run_raises_typed_credential_error(status, code, expected):
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://example.test/tasks")
    )
    remote = APIStatusError("private detail", response=response, body={"code": code})
    sdk = NS(tasks=NS(run=AsyncMock(side_effect=remote)))
    with pytest.raises(expected) as caught:
        asyncio.run(tasks.Tasks(client=sdk).run(device_id="device", task="test task"))
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert "private detail" not in str(caught.value)


def test_cloud_helpers_do_not_import_sdk():
    for package, name in (
        ("billing", "checkout"),
        ("transport", "device_flow"),
        ("transport", "presigned_transfer"),
    ):
        path = REPO_ROOT / "mobilerun/clients/cloud" / package / f"{name}.py"
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(
                    not alias.name.startswith("mobilerun_sdk") for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("mobilerun_sdk")


@pytest.mark.parametrize(
    "error_type,expected",
    [(APIConnectionError, CloudConnectionError), (APITimeoutError, CloudTimeout)],
)
def test_transport_errors(error_type, expected):
    error = error_type(request=httpx.Request("GET", "https://private.test"))
    client = NS(tasks=NS(get_status=AsyncMock(side_effect=error)))
    with pytest.raises(expected) as raised:
        asyncio.run(tasks.Tasks(client=client).status("id"))
    assert raised.value.__cause__ is None and raised.value.__context__ is None


@pytest.mark.parametrize("content", ["{broken", "[]", '{"api_key": 123}'])
def test_corrupt_credentials_are_not_silent_logout(tmp_path, content):
    path = tmp_path / "credentials.json"
    path.write_text(content)
    with pytest.raises(CredentialFormatError):
        LoginStore(path).load()


def test_unreadable_credentials_are_not_silent_logout(tmp_path):
    with pytest.raises(CredentialReadError):
        LoginStore(tmp_path).load()


def test_missing_credentials_are_logged_out(tmp_path):
    assert LoginStore(tmp_path / "missing").load() is None


def test_stream_failure_is_sanitized_and_detached():
    class Stream:
        async def iter_lines(self):
            yield "data: {}"
            raise httpx.ReadError("signed URL containing private token")

    @asynccontextmanager
    async def attach(*args, **kwargs):
        yield Stream()

    client = NS(tasks=NS(with_streaming_response=NS(attach=attach)))

    async def consume():
        return [line async for line in tasks.Tasks(client=client).progress("id")]

    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(consume())
    assert "private" not in str(raised.value)
    assert raised.value.__cause__ is None and raised.value.__context__ is None


def test_tasks_list_paginates_and_forwards_status():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    endpoint = AsyncMock(
        side_effect=[
            SimpleNamespace(
                items=["one", "two"], pagination=SimpleNamespace(has_next=True)
            ),
            SimpleNamespace(
                items=["three"], pagination=SimpleNamespace(has_next=False)
            ),
        ]
    )
    result = asyncio.run(
        tasks.Tasks(client=NS(tasks=NS(list=endpoint))).list(status="running", limit=3)
    )
    assert result == ["one", "two", "three"]
    assert endpoint.await_args_list[0].kwargs == {
        "page": 1,
        "page_size": 3,
        "status": "running",
    }
    assert endpoint.await_args_list[1].kwargs == {
        "page": 2,
        "page_size": 3,
        "status": "running",
    }
