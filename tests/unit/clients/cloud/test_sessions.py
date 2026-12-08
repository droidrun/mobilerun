"""Cloud authentication, account SDK access and task recovery."""

import asyncio
import json
import os
import stat
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import APIConnectionError, APIStatusError

from mobilerun.clients.cloud.billing import operations as operation_table
from mobilerun.clients.cloud.resources.api_keys import ApiKeys
from mobilerun.clients.cloud.transport import client
from mobilerun.clients.cloud.transport import device_flow as deviceauth
from mobilerun.clients.cloud.transport.device_flow import DeviceAuthorization
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.core.operator.cloud import CloudTaskOperator
from mobilerun.errors.cloud import (
    BillingError,
    CloudAuthenticationError,
    CloudConnectionError,
    CloudPermissionDenied,
    CloudServiceUnavailable,
)
from mobilerun.models.billing import Billing


def fake_client(monkeypatch, error=None):
    endpoint = AsyncMock(side_effect=error)
    context = AsyncMock()
    context.__aenter__.return_value = SimpleNamespace(
        devices=SimpleNamespace(list=endpoint)
    )

    def factory(*args, **kwargs):
        return context

    monkeypatch.setattr(client, "cloud_client", factory)
    return endpoint


def test_valid_key_uses_sdk(monkeypatch):
    endpoint = fake_client(monkeypatch)
    asyncio.run(ApiKeys(api_key="example-key", billing="included").validate())
    assert endpoint.await_args.kwargs["page_size"] == 1


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, CloudAuthenticationError),
        (403, CloudPermissionDenied),
        (500, CloudServiceUnavailable),
    ],
)
def test_http_errors(monkeypatch, status, expected):
    response = httpx.Response(
        status, request=httpx.Request("GET", "https://cloud.example/devices")
    )
    error = APIStatusError("private response", response=response, body=None)
    fake_client(monkeypatch, error)
    with pytest.raises(expected, match=f"HTTP {status}") as raised:
        asyncio.run(ApiKeys(api_key="key", billing="included").validate())
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert "private response" not in str(raised.value)


def test_network_error(monkeypatch):
    error = APIConnectionError(request=httpx.Request("GET", "https://example.com"))
    fake_client(monkeypatch, error)
    with pytest.raises(CloudConnectionError):
        asyncio.run(ApiKeys(api_key="key", billing="included").validate())


def test_device_code_request_does_not_leak_auth_transport_details(monkeypatch, caplog):
    secret = "auth-transport-canary"

    def respond(request):
        assert request.url.path == "/device/code"
        assert json.loads(request.content)["client_id"] == "client"
        return httpx.Response(403, text=secret)

    fake = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(deviceauth.httpx, "AsyncClient", lambda: fake)
    caplog.set_level("DEBUG", logger="httpx")
    with pytest.raises(CloudPermissionDenied) as raised:
        asyncio.run(
            DeviceAuthorization(
                f"https://{secret}.test", billing="no_commerce"
            ).request_code("client")
        )
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert secret not in str(raised.value) and secret not in caplog.text
    assert fake.is_closed


def test_login_stores_keep_separate_credentials(tmp_path):
    first = LoginStore(tmp_path / "first" / "login.json")
    second = LoginStore(tmp_path / "second" / "login.json")
    first.save({"api_key": "first"})
    second.save({"access_token": "second"})
    assert first.clear()
    assert first.load() is None
    assert second.load() == {"access_token": "second"}


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_save_token_writes_private_file_and_repairs_directory_permissions(
    monkeypatch, tmp_path
):
    credential_dir = tmp_path / "credentials"
    credential_dir.mkdir(mode=0o755)
    credential_file = credential_dir / "mobilerun-cloud.json"
    monkeypatch.setattr(
        LoginStore, "from_settings", lambda: LoginStore(credential_file)
    )

    path = LoginStore.from_settings().save(
        {
            "access_token": "secret-token",
            "auth_url": "https://cloud.mobilerun.ai/api/auth",
        }
    )

    assert path == credential_file
    assert json.loads(path.read_text()) == {
        "access_token": "secret-token",
        "auth_url": "https://cloud.mobilerun.ai/api/auth",
    }
    if os.name != "nt":
        assert _mode(credential_dir) == 0o700
        assert _mode(path) == 0o600


def test_save_token_overwrites_existing_token_privately(monkeypatch, tmp_path):
    credential_dir = tmp_path / "credentials"
    credential_dir.mkdir()
    credential_file = credential_dir / "mobilerun-cloud.json"
    credential_file.write_text("old")
    if os.name != "nt":
        os.chmod(credential_file, 0o644)
    monkeypatch.setattr(
        LoginStore, "from_settings", lambda: LoginStore(credential_file)
    )

    LoginStore.from_settings().save(
        {"access_token": "new-token", "auth_url": "https://auth.example"}
    )

    assert json.loads(credential_file.read_text()) == {
        "access_token": "new-token",
        "auth_url": "https://auth.example",
    }
    if os.name != "nt":
        assert _mode(credential_file) == 0o600


def test_clear_credentials_removes_file_and_is_idempotent(monkeypatch, tmp_path):
    credential_file = tmp_path / "credentials" / "mobilerun-cloud.json"
    credential_file.parent.mkdir()
    credential_file.write_text("{}")
    monkeypatch.setattr(
        LoginStore, "from_settings", lambda: LoginStore(credential_file)
    )

    assert LoginStore.from_settings().clear() is True
    assert credential_file.exists() is False
    assert LoginStore.from_settings().clear() is False


def _device_code(*, expires_in=60):
    return deviceauth.CodeResponse(
        device_code="device-code",
        user_code="USER",
        verification_uri="https://example.test",
        verification_uri_complete="https://example.test/complete",
        expires_in=expires_in,
        interval=1,
    )


def _mock_auth_http(monkeypatch, respond):
    client = httpx.AsyncClient
    monkeypatch.setattr(
        deviceauth.httpx,
        "AsyncClient",
        lambda: client(transport=httpx.MockTransport(respond)),
    )


@pytest.mark.parametrize(
    "method,args",
    [
        ("request_code", ("client",)),
        ("poll_token", ("client", _device_code())),
        ("fetch_session", ("token",)),
    ],
)
def test_auth_refuses_invalid_billing_before_transport(monkeypatch, method, args):
    monkeypatch.setattr(
        deviceauth.httpx, "AsyncClient", lambda: pytest.fail("auth transport opened")
    )
    invalid_billing = "invalid-billing-canary"
    auth = DeviceAuthorization("https://auth.example", billing=invalid_billing)
    with pytest.raises(BillingError) as raised:
        asyncio.run(getattr(auth, method)(*args))
    assert (
        raised.value.operation
        == {
            "request_code": "Request device code",
            "poll_token": "Exchange device code",
            "fetch_session": "Retrieve authentication session",
        }[method]
    )
    assert invalid_billing not in str(raised.value)


@pytest.mark.parametrize(
    "method,args",
    [
        ("request_code", ("client",)),
        ("poll_token", ("client", _device_code())),
        ("fetch_session", ("token",)),
    ],
)
def test_auth_transport_error_uses_billing_table_label(monkeypatch, method, args):
    key = f"DeviceAuthorization.{method}"
    operations = dict(operation_table.OPERATIONS)
    operations[key] = replace(operations[key], label="Authenticate device fixture")
    monkeypatch.setattr(operation_table, "OPERATIONS", operations)

    def fail(request):
        raise httpx.ConnectError("offline", request=request)

    _mock_auth_http(monkeypatch, fail)
    monkeypatch.setattr(deviceauth.asyncio, "sleep", AsyncMock())
    auth = DeviceAuthorization("https://auth.example", billing="no_commerce")
    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(getattr(auth, method)(*args))
    assert raised.value.operation == "Authenticate device fixture"


@pytest.mark.parametrize(
    "reason,second_delay", [("authorization_pending", 2.0), ("slow_down", 5.0)]
)
def test_poll_token_retries_until_approved(monkeypatch, reason, second_delay):
    monkeypatch.setenv("MOBILERUN_DEVICE_AUTH_MIN_POLL_INTERVAL", "2.0")
    monkeypatch.setenv("MOBILERUN_DEVICE_AUTH_SLOW_DOWN_BUMP", "3.0")
    calls, sleeps = [], []

    def respond(request):
        assert request.url.path == "/device/token"
        assert json.loads(request.content) == {
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "device_code": "device-code",
            "client_id": "client",
        }
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(400, json={"error": reason})
        return httpx.Response(200, json={"access_token": "token"})

    _mock_auth_http(monkeypatch, respond)
    monkeypatch.setattr(
        deviceauth.asyncio, "sleep", AsyncMock(side_effect=sleeps.append)
    )
    auth = DeviceAuthorization("https://auth.example/", billing="included")
    assert asyncio.run(auth.poll_token("client", _device_code())) == "token"
    assert len(calls) == 2
    assert sleeps == [2.0, second_delay]


@pytest.mark.parametrize(
    "reason,expected",
    [("authorization_pending", "expired_token"), ("access_denied", "access_denied")],
)
def test_poll_token_raises_on_expiration_or_denial(monkeypatch, reason, expected):
    _mock_auth_http(
        monkeypatch, lambda request: httpx.Response(400, json={"error": reason})
    )
    monkeypatch.setattr(deviceauth.asyncio, "sleep", AsyncMock())
    auth = DeviceAuthorization("https://auth.example", billing="included")
    with pytest.raises(deviceauth.DeviceAuthError, match=expected):
        asyncio.run(auth.poll_token("client", _device_code(expires_in=0)))


def _client_options(monkeypatch, *, api_key=None):
    monkeypatch.setattr(client, "AsyncMobilerun", lambda **options: options)
    return client.cloud_client(api_key, billing=Billing.NO_COMMERCE)


@pytest.mark.parametrize(
    "explicit,expected",
    [("explicit-secret", "explicit-secret"), (None, "environment-secret")],
    ids=["explicit", "environment"],
)
def test_key_precedence_over_saved_login(monkeypatch, tmp_path, explicit, expected):
    monkeypatch.setenv("MOBILERUN_API_KEY", "environment-secret")
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "credentials" / "mobilerun-cloud.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"api_key": "saved-secret"}))

    assert _client_options(monkeypatch, api_key=explicit)["api_key"] == expected


@pytest.mark.parametrize("field", ["api_key", "access_token"])
def test_saved_login_key_variants(monkeypatch, tmp_path, field):
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = tmp_path / "credentials" / "mobilerun-cloud.json"
    path.parent.mkdir()
    path.write_text(json.dumps({field: "saved-secret"}))

    assert _client_options(monkeypatch)["api_key"] == "saved-secret"


def test_missing_credentials_raises_safe_auth_error(monkeypatch, tmp_path):
    from mobilerun.errors import CloudAuthRequired

    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))

    with pytest.raises(CloudAuthRequired) as error:
        client.cloud_client(billing=Billing.NO_COMMERCE)
    assert "mobilerun account login" in str(error.value)
    assert "secret" not in str(error.value)


def test_default_base_url_comes_from_settings(monkeypatch):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("MOBILERUN_API_KEY", "test-secret")
    assert (
        _client_options(monkeypatch)["base_url"]
        == get_settings().MOBILERUN_CLOUD_BASE_URL
    )


def test_progress_disconnect_polls_without_stopping():
    @asynccontextmanager
    async def attach(task_id, *, timeout):
        raise httpx.ReadError("disconnect")
        yield

    status = AsyncMock(
        return_value=SimpleNamespace(
            status="completed", succeeded=True, message="ok", steps=1
        )
    )
    stop = AsyncMock()
    service = SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(id="id")),
        with_streaming_response=SimpleNamespace(attach=attach),
        get_status=status,
        stop=stop,
    )
    operator = CloudTaskOperator(
        client=SimpleNamespace(tasks=service), billing=Billing.PAID
    )
    phone = SimpleNamespace(
        device_id="phone", info=lambda: SimpleNamespace(backend="cloud")
    )
    result = asyncio.run(operator.do(phone, "fake"))
    assert result.success
    status.assert_awaited_once_with("id")
    stop.assert_not_awaited()
