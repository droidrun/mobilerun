"""Cloud authentication, account SDK access and task recovery."""

import asyncio
import json
import os
import stat
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mobilerun_core.errors import CloudCredentialsRequired
from mobilerun_sdk import APIConnectionError, APIStatusError
from pydantic import SecretStr

from mobilerun.clients.cloud.resources.api_keys import ApiKeys
from mobilerun.clients.cloud.transport import client
from mobilerun.clients.cloud.transport import device_flow as deviceauth
from mobilerun.clients.cloud.transport.device_flow import DeviceAuthorization
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.models.auth import CodeResponse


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


@pytest.mark.parametrize(
    "status", [401, None], ids=["http-rejection", "connection-failure"]
)
def test_key_validation_preserves_sdk_errors(monkeypatch, status):
    request = httpx.Request("GET", "https://cloud.example/devices")
    error = (
        APIConnectionError(request=request)
        if status is None
        else APIStatusError(
            "private response",
            response=httpx.Response(status, request=request),
            body=None,
        )
    )
    fake_client(monkeypatch, error)
    with pytest.raises(type(error)) as raised:
        asyncio.run(ApiKeys(api_key="key").validate())
    assert raised.value is error


def test_device_code_request_does_not_leak_auth_transport_details(monkeypatch, caplog):
    secret = "auth-transport-canary"

    def respond(request):
        assert request.url.path == "/device/code"
        assert json.loads(request.content)["client_id"] == "client"
        return httpx.Response(403, text=secret)

    fake = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(deviceauth.httpx, "AsyncClient", lambda: fake)
    caplog.set_level("DEBUG", logger="httpx")
    with pytest.raises(httpx.HTTPStatusError) as raised:
        asyncio.run(
            DeviceAuthorization(f"https://{secret}.test").request_code("client")
        )
    assert raised.value.response.status_code == 403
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


@pytest.mark.parametrize("existing", [False, True], ids=["create", "replace"])
def test_save_token_is_private(tmp_path, existing):
    credential_dir = tmp_path / "credentials"
    credential_dir.mkdir(mode=0o755)
    credential_file = credential_dir / "mobilerun-cloud.json"
    if existing:
        credential_file.write_text("old")
        credential_file.chmod(0o644)
    payload = {"access_token": "secret-token", "auth_url": "https://auth.example"}
    path = LoginStore(credential_file).save(payload)

    assert path == credential_file
    assert json.loads(path.read_text()) == payload
    if os.name != "nt":
        assert _mode(credential_dir) == 0o700
        assert _mode(path) == 0o600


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
    return CodeResponse(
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
    with pytest.raises(httpx.ConnectError) as raised:
        asyncio.run(getattr(auth, method)(*args))
    assert str(raised.value) == "offline"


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
    from mobilerun_core.config.settings import get_settings as core_settings

    core_settings.cache_clear()
    sdk = client.cloud_client(api_key)
    try:
        return {"api_key": sdk.api_key, "base_url": str(sdk.base_url).rstrip("/")}
    finally:
        asyncio.run(sdk.close())
        core_settings.cache_clear()


def test_cloud_client_uses_core_environment_and_saved_base_url(monkeypatch, tmp_path):
    from mobilerun_core.config.settings import get_settings as core_settings

    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.delenv("MOBILERUN_BASE_URL", raising=False)
    monkeypatch.delenv("MOBILERUN_API_BASE_URL", raising=False)
    monkeypatch.delenv("MOBILERUN_CLOUD_BASE_URL", raising=False)
    monkeypatch.setenv("MOBILERUN_CLOUD_API_KEY", "cloud-key")
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    LoginStore.from_settings().save({"base_url": "https://saved.example/v1"})
    core_settings.cache_clear()
    try:
        sdk = client.cloud_client()
        assert sdk.api_key == "cloud-key"
        assert str(sdk.base_url).rstrip("/") == "https://saved.example/v1"
        asyncio.run(sdk.close())
    finally:
        core_settings.cache_clear()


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
    from mobilerun_core.config.settings import get_settings as core_settings

    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.delenv("MOBILERUN_CLOUD_API_KEY", raising=False)
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))

    core_settings.cache_clear()
    try:
        with pytest.raises(CloudCredentialsRequired) as error:
            client.cloud_client()
    finally:
        core_settings.cache_clear()
    assert "mobilerun account login" in str(error.value)
    assert "secret" not in str(error.value)


def test_cloud_client_does_not_mask_unrelated_runtime_errors(monkeypatch):
    class BrokenRun:
        @property
        def client(self):
            raise RuntimeError("unexpected failure")

    monkeypatch.setattr(client, "core_session", lambda **kwargs: BrokenRun())
    with pytest.raises(RuntimeError, match="unexpected failure"):
        client.cloud_client()


def test_default_base_url_comes_from_settings(monkeypatch):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("MOBILERUN_API_KEY", "test-secret")
    assert (
        _client_options(monkeypatch)["base_url"]
        == get_settings().MOBILERUN_CLOUD_BASE_URL
    )


@pytest.mark.parametrize("field", ["api_key", "access_token"])
def test_core_session_defers_environment_and_saved_login_to_core(
    monkeypatch, tmp_path, field
):
    store = LoginStore(tmp_path / "login.json")
    store.save({field: "saved-secret"})
    monkeypatch.setattr(LoginStore, "from_settings", lambda: store)
    monkeypatch.setattr(client, "CoreMobilerun", lambda **options: options)
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    assert client.core_session()["bearer"] is None
    monkeypatch.setenv("MOBILERUN_API_KEY", "environment-secret")
    assert client.core_session(base_url="https://example.test") == {
        "bearer": None,
        "base_url": "https://example.test",
    }


def test_core_session_missing_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(
        LoginStore, "from_settings", lambda: LoginStore(tmp_path / "missing")
    )

    async def local_only():
        async with client.core_session() as run:
            assert run.local is not None

    asyncio.run(local_only())


def test_core_session_passes_empty_explicit_key_to_core(monkeypatch):
    monkeypatch.setattr(client, "CoreMobilerun", lambda **options: options)
    assert client.core_session(api_key="")["bearer"] == ""


def test_core_session_explicit_key_takes_precedence(monkeypatch):
    monkeypatch.setenv("MOBILERUN_API_KEY", "environment-secret")
    monkeypatch.setattr(client, "CoreMobilerun", lambda **options: options)
    assert client.core_session(api_key="explicit-secret")["bearer"] == "explicit-secret"
