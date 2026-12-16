"""Cloud authentication, account SDK access and task recovery."""

import asyncio
import json
import os
import stat
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_sdk import APIConnectionError, APIStatusError
from pydantic import SecretStr

from mobilerun.clients.cloud.resources.api_keys import ApiKeys
from mobilerun.clients.cloud.transport import client
from mobilerun.clients.cloud.transport import device_flow as deviceauth
from mobilerun.clients.cloud.transport.device_flow import DeviceAuthorization
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.errors.cloud import (
    CloudAuthenticationError,
    CloudConnectionError,
    CloudPermissionDenied,
    CloudServiceUnavailable,
)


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
    asyncio.run(ApiKeys(api_key="example-key").validate())
    assert endpoint.await_args.kwargs["page_size"] == 1


def test_missing_credentials_hint_identifies_extension_client():
    from mobilerun.errors.cloud import CloudAuthRequired

    message = str(CloudAuthRequired(code="credentials_required"))
    assert "pass api_key= (cloud extensions: client=)" in message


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
        asyncio.run(ApiKeys(api_key="key").validate())
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert "private response" not in str(raised.value)


def test_network_error(monkeypatch):
    error = APIConnectionError(request=httpx.Request("GET", "https://example.com"))
    fake_client(monkeypatch, error)
    with pytest.raises(CloudConnectionError):
        asyncio.run(ApiKeys(api_key="key").validate())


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
            DeviceAuthorization(f"https://{secret}.test").request_code("client")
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
    assert second.load() == {"access_token": SecretStr("second")}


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


def test_device_session_uses_saved_token_as_http_bearer(monkeypatch, tmp_path):
    store = LoginStore(tmp_path / "login.json")
    store.save({"access_token": "fixture-session-token"})

    def respond(request):
        assert request.headers["Authorization"] == "Bearer fixture-session-token"
        return httpx.Response(200, json={"user": {"id": "fixture-user"}})

    _mock_auth_http(monkeypatch, respond)
    credentials = store.load()
    assert credentials is not None
    auth = DeviceAuthorization("https://auth.example")
    assert asyncio.run(auth.fetch_session(credentials["access_token"])) == {
        "user": {"id": "fixture-user"}
    }


@pytest.mark.parametrize(
    "method,args",
    [
        ("request_code", ("client",)),
        ("poll_token", ("client", _device_code())),
        ("fetch_session", ("token",)),
    ],
)
def test_auth_transport_error_uses_operation_label(monkeypatch, method, args):
    def fail(request):
        raise httpx.ConnectError("offline", request=request)

    _mock_auth_http(monkeypatch, fail)
    monkeypatch.setattr(deviceauth.asyncio, "sleep", AsyncMock())
    auth = DeviceAuthorization("https://auth.example")
    with pytest.raises(CloudConnectionError) as raised:
        asyncio.run(getattr(auth, method)(*args))
    assert (
        raised.value.operation
        == {
            "request_code": "Request device code",
            "poll_token": "Exchange device code",
            "fetch_session": "Retrieve authentication session",
        }[method]
    )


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
    auth = DeviceAuthorization("https://auth.example/")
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
    auth = DeviceAuthorization("https://auth.example")
    with pytest.raises(deviceauth.DeviceAuthError, match=expected):
        asyncio.run(auth.poll_token("client", _device_code(expires_in=0)))


def _client_options(monkeypatch, *, api_key=None):
    monkeypatch.setattr(client, "_GuardedCloudClient", lambda **options: options)
    return client.cloud_client(api_key)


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
        client.cloud_client()
    assert "mobilerun account login" in str(error.value)
    assert "secret" not in str(error.value)


def test_default_base_url_comes_from_settings(monkeypatch):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("MOBILERUN_API_KEY", "test-secret")
    assert (
        _client_options(monkeypatch)["base_url"]
        == get_settings().MOBILERUN_CLOUD_BASE_URL
    )


@pytest.fixture
def fake_core(monkeypatch):
    class FakeCore:
        options = []
        fail_entry = False

        def __init__(self, **kwargs):
            self.options.append(kwargs)

        async def __aenter__(self):
            if self.fail_entry:
                raise RuntimeError("failure")
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(client, "CoreMobilerun", FakeCore)
    return FakeCore


@pytest.mark.parametrize("field", ["api_key", "access_token"])
def test_core_session_resolves_environment_then_saved_login(
    monkeypatch, tmp_path, field, fake_core
):
    store = LoginStore(tmp_path / "login.json")
    store.save({field: "saved-secret"})
    monkeypatch.setattr(LoginStore, "from_settings", lambda: store)
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    options = fake_core.options

    async def check():
        async with client.core_session():
            sdk = options[-1]["client"]
            assert sdk.api_key == "saved-secret"
            assert isinstance(sdk, client._GuardedCloudClient)
        assert sdk.is_closed()
        monkeypatch.setenv("MOBILERUN_API_KEY", "environment-secret")
        async with client.core_session(
            base_url="https://example.test", hitl_gate="gate"
        ):
            sdk = options[-1]["client"]
            assert sdk.api_key == "environment-secret"
            assert str(sdk.base_url) == "https://example.test"
            assert options[-1]["hitl_gate"] == "gate"
        assert sdk.is_closed()

    asyncio.run(check())


def test_core_session_missing_credentials(monkeypatch, tmp_path):
    from mobilerun.errors import CloudAuthRequired

    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(
        LoginStore, "from_settings", lambda: LoginStore(tmp_path / "missing")
    )

    async def check():
        async with client.core_session():
            pass

    with pytest.raises(CloudAuthRequired) as error:
        asyncio.run(check())
    assert error.value.code == "credentials_required"


def test_core_session_explicit_key_takes_precedence(monkeypatch, fake_core):
    monkeypatch.setenv("MOBILERUN_API_KEY", "environment-secret")

    async def check():
        async with client.core_session(api_key="explicit-secret"):
            assert fake_core.options[-1]["client"].api_key == "explicit-secret"

    asyncio.run(check())


@pytest.mark.parametrize("failure", ["none", "body", "entry"])
def test_core_session_owns_only_original_sdk(monkeypatch, fake_core, failure):
    sdk = AsyncMock()
    sdk.__aenter__.return_value = sdk

    async def close_sdk(*args):
        await sdk.close()

    sdk.__aexit__.side_effect = close_sdk
    fake_core.fail_entry = failure == "entry"
    monkeypatch.setattr(client, "cloud_client", lambda *args: sdk)

    async def check():
        async with client.core_session(api_key="test", hitl_gate="gate"):
            if failure == "body":
                raise RuntimeError("failure")

    if failure == "none":
        asyncio.run(check())
    else:
        with pytest.raises(RuntimeError, match="failure"):
            asyncio.run(check())
    assert fake_core.options[-1] == {"client": sdk, "hitl_gate": "gate"}
    sdk.__aexit__.assert_awaited_once()
    sdk.close.assert_awaited_once()


def test_selection_falls_back_to_local_without_credentials(monkeypatch, tmp_path):
    from mobilerun.cli.devices.base.selection import open_client
    from mobilerun.errors import CloudAuthRequired

    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(
        LoginStore, "from_settings", lambda: LoginStore(tmp_path / "missing")
    )

    async def check():
        async with open_client() as core:
            assert core is not None
        with pytest.raises(CloudAuthRequired, match="No cloud API key found"):
            async with open_client(cloud=True):
                pass

    asyncio.run(check())


def test_progress_disconnect_polls_without_stopping():
    @asynccontextmanager
    async def attach(task_id, *, timeout):
        raise httpx.ReadError("disconnect")
        yield

    status = AsyncMock(
        return_value=SimpleNamespace(
            status="completed", terminal=True, succeeded=True, message="ok", steps=1
        )
    )
    stop = AsyncMock()
    service = SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(id="id")),
        with_streaming_response=SimpleNamespace(attach=attach),
        get_status=status,
        stop=stop,
    )
    operator = CloudAgentOperator(client=SimpleNamespace(tasks=service))
    phone = SimpleNamespace(
        device_id="phone", info=lambda: SimpleNamespace(backend="cloud")
    )
    result = asyncio.run(operator.do(phone, "fake"))
    assert result.success
    status.assert_awaited_once_with("id")
    stop.assert_not_awaited()
