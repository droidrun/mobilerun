"""Account login, credential commands and private file storage."""

import asyncio
import json
import os
import stat
import subprocess
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from pydantic import SecretStr

import mobilerun.cli.credentials as group
from mobilerun.cli.app import cli
from mobilerun.clients.cloud.resources import api_keys
from mobilerun.clients.cloud.transport.device_flow import (
    DeviceAuthorization,
    DeviceToken,
)
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.core.credentials import store as credential_store
from mobilerun.core.credentials.store import LocalCredentialStore
from mobilerun.errors import CloudAPIError, InvalidAPIKeyError
from tests.support.devices import FakeDriver, fake_device
from tests.unit.clients.cloud.test_sessions import _mock_auth_http


class FakeVault:
    def __init__(self, **kwargs):
        pass

    async def close(self):
        pass


def test_account_help_and_commands():
    runner = CliRunner()
    help_result = runner.invoke(cli, ["account", "--help"])
    assert help_result.exit_code == 0
    assert all(name in help_result.output for name in ("login", "logout", "status"))
    root = runner.invoke(cli, ["--help"])
    assert root.exit_code == 0
    assert all(name in root.output for name in ("account", "device", "macro", "doctor"))
    assert "  agent " in root.output
    assert "llm" not in root.output
    assert runner.invoke(cli, ["llm", "--help"]).exit_code == 2
    agent = runner.invoke(cli, ["agent", "--help"])
    assert agent.exit_code == 0
    assert "  run " in agent.output


def _device_login(monkeypatch, tmp_path, metadata, complete=""):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_AUTH_URL", "https://auth.example.test")
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    calls = []

    def respond(request):
        calls.append(request.url.path)
        if request.url.path == "/device/code":
            return httpx.Response(
                200,
                json={
                    "device_code": "private-device-code",
                    "verification_uri": "https://example.test",
                    "verification_uri_complete": complete,
                    "user_code": "ABCD",
                    "expires_in": 60,
                },
            )
        if request.url.path == "/device/token":
            return httpx.Response(
                200,
                json={
                    "access_token": "fixture-login",
                    "token_type": "Bearer",
                    **metadata,
                },
            )
        assert request.url.path == "/get-session"
        return httpx.Response(200, json={"user": {"email": "tester@example.test"}})

    _mock_auth_http(monkeypatch, respond)
    result = CliRunner().invoke(cli, ["account", "login"])
    assert result.exit_code == 0, result.output
    assert "private-device-code" not in result.output
    assert "fixture-login" not in result.output
    return result, calls


@pytest.mark.parametrize("mode", ["wide", "narrow", "pipe", "error", "encoding"])
def test_login_qr(monkeypatch, tmp_path, mode):
    import webbrowser
    from io import StringIO
    from unittest.mock import Mock

    import segno

    url = "https://example.test/verify?code=ABCD"
    browser = Mock()
    monkeypatch.setattr(webbrowser, "open", browser)
    with CliRunner().isolation():
        stream_type = type(sys.stderr)
    monkeypatch.setattr(
        stream_type, "isatty", lambda stream: stream is sys.stderr and mode != "pipe"
    )
    width = 10 if mode == "narrow" else 120
    monkeypatch.setattr(
        stream_type, "fileno", lambda stream: 2 if stream is sys.stderr else 1
    )
    monkeypatch.setattr(
        os,
        "get_terminal_size",
        lambda fd=1: os.terminal_size((width if fd == 2 else 80, 40)),
    )
    if mode == "encoding":
        monkeypatch.setattr(
            stream_type,
            "encoding",
            property(lambda stream: "ascii" if stream is sys.stderr else "utf-8"),
        )
    if mode == "error":
        monkeypatch.setattr(segno, "make_qr", Mock(side_effect=ValueError))

    result, _ = _device_login(monkeypatch, tmp_path, {}, complete=url)
    browser.assert_called_once_with(url)
    assert "Visit: https://example.test" in result.stdout
    assert "Code:  ABCD" in result.stdout
    if mode == "wide":
        expected = StringIO()
        segno.make_qr(url).terminal(out=expected, compact=True)
        assert result.stderr == "".join(
            f"\x1b[97;40m{line}\x1b[0m\n" for line in expected.getvalue().splitlines()
        )
    else:
        assert not result.stderr


def test_login_flow(monkeypatch, tmp_path):
    result, calls = _device_login(
        monkeypatch, tmp_path, {"expires_in": 60, "scope": "openid"}
    )
    assert calls == ["/device/code", "/device/token", "/get-session"]
    assert "Logged in as tester@example.test." in result.output
    assert json.loads(LoginStore.from_settings().path.read_text()) == {
        "access_token": "fixture-login",
        "auth_url": "https://auth.example.test",
    }


def test_scoped_login_out_of_range_expiry(monkeypatch, tmp_path):
    result, calls = _device_login(
        monkeypatch, tmp_path, {"credential_type": "api_key", "expires_in": 10**12}
    )
    assert calls == ["/device/code", "/device/token"]
    saved = json.loads(LoginStore.from_settings().path.read_text())
    assert saved["api_key"] == "fixture-login"
    assert "expires_at" not in saved
    assert "Expires:" not in result.output


def test_scoped_login(monkeypatch, tmp_path):
    result, calls = _device_login(
        monkeypatch,
        tmp_path,
        {
            "credential_type": "api_key",
            "expires_in": 7776000,
            "scope": "device:control device:read task:read",
        },
    )
    assert calls == ["/device/code", "/device/token"]
    path = LoginStore.from_settings().path
    saved = json.loads(path.read_text())
    assert saved["api_key"] == "fixture-login"
    assert saved["auth_type"] == "api_key"
    assert saved["auth_url"] == "https://auth.example.test"
    assert saved["scope"] == "device:control device:read task:read"
    assert "access_token" not in saved
    assert "." not in saved["saved_at"] and "." not in saved["expires_at"]
    assert datetime.fromisoformat(saved["expires_at"]) - datetime.fromisoformat(
        saved["saved_at"]
    ) == timedelta(seconds=7776000)
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "Logged in with a scoped API key." in result.output
    assert "Credentials saved to" in result.output
    assert f"Expires: {saved['expires_at']}" in result.output


@pytest.mark.parametrize(
    "scope,display",
    [
        ("device:control task:read device:read", "device: control, read\ntask: read"),
        ("", "none"),
    ],
)
def test_scoped_status(monkeypatch, tmp_path, scope, display):
    from mobilerun.core.workspace import Workspace
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setattr(
        Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner", user_id="user", auth_method="api_key"
            )
        ),
    )
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    store = LoginStore.from_settings()
    store.save(
        {"api_key": "fixture-login", "scope": scope, "expires_at": "unknown date"}
    )
    runner = CliRunner()
    result = runner.invoke(cli, ["account", "status"])
    assert result.exit_code == 0
    assert f"Permissions: {display}" in result.output
    assert "Expires: unknown date" in result.output
    payload = json.loads(runner.invoke(cli, ["account", "status", "--json"]).output)
    assert payload["scope"] == scope
    assert payload["expires_at"] == "unknown date"
    monkeypatch.setenv("MOBILERUN_API_KEY", "fixture-env")
    result = runner.invoke(cli, ["account", "status"])
    assert "Permissions" not in result.output and "Expires" not in result.output
    payload = json.loads(runner.invoke(cli, ["account", "status", "--json"]).output)
    assert "scope" not in payload and "expires_at" not in payload


@pytest.mark.parametrize(
    "state,expected",
    [(True, "Logged out."), (False, "Not logged in.")],
    ids=["logged-in", "logged-out"],
)
def test_logout_states(monkeypatch, state, expected):
    monkeypatch.setattr(LoginStore, "clear", lambda self: state)
    result = CliRunner().invoke(cli, ["account", "logout"])
    assert result.exit_code == 0
    assert expected in result.output


def test_status_states(monkeypatch):
    from mobilerun.core.workspace import Workspace
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setattr(
        Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner", user_id="123", auth_method="session"
            )
        ),
    )
    monkeypatch.setattr(LoginStore, "load", lambda self: None)
    result = CliRunner().invoke(cli, ["account", "status"])
    assert result.exit_code != 0
    assert "Not logged in" in result.output
    monkeypatch.setattr(
        LoginStore, "load", lambda self: {"access_token": "placeholder"}
    )
    monkeypatch.setattr(
        DeviceAuthorization,
        "fetch_session",
        AsyncMock(return_value={"user": {"email": "tester@example.test", "id": "123"}}),
    )
    result = CliRunner().invoke(cli, ["account", "status"])
    assert result.exit_code == 0
    assert "tester@example.test" in result.output


def test_login_auth_url_option_and_environment(monkeypatch, tmp_path):
    calls = []
    import importlib

    login_module = importlib.import_module("mobilerun.cli.auth.login")

    def make_auth(url):
        calls.append(url)
        return DeviceAuthorization(url)

    monkeypatch.setattr(login_module, "DeviceAuthorization", make_auth)
    code = SimpleNamespace(
        verification_uri="https://example.test",
        user_code="ABCD",
        verification_uri_complete="",
        expires_in=60,
    )
    monkeypatch.setenv("MOBILERUN_AUTH_URL", "https://env.example.test")
    monkeypatch.setattr(
        DeviceAuthorization,
        "request_code",
        AsyncMock(side_effect=lambda client: calls.append(client) or code),
    )
    monkeypatch.setattr(
        DeviceAuthorization,
        "poll_credential",
        AsyncMock(
            return_value=DeviceToken(SecretStr("placeholder"), False, None, None)
        ),
    )
    monkeypatch.setattr(LoginStore, "save", lambda *args: tmp_path / "auth.json")
    monkeypatch.setattr(
        DeviceAuthorization, "fetch_session", AsyncMock(return_value=None)
    )
    runner = CliRunner()
    assert runner.invoke(cli, ["account", "login"]).exit_code == 0
    assert (
        runner.invoke(
            cli,
            [
                "account",
                "login",
                "--auth-url",
                "https://option.example.test",
                "--client-id",
                "custom",
            ],
        ).exit_code
        == 0
    )
    assert calls == [
        "https://env.example.test",
        "mobilerun-cli",
        "https://option.example.test",
        "custom",
    ]


def test_api_key_login_validates_and_saves_privately(monkeypatch, tmp_path):
    key = "fake-api-key-9876"
    path = tmp_path / "credentials.json"
    monkeypatch.setattr(LoginStore, "from_settings", lambda: LoginStore(path))
    monkeypatch.setattr(api_keys.ApiKeys, "validate", AsyncMock())
    result = CliRunner().invoke(cli, ["account", "login", "--api-key", key])
    assert result.exit_code == 0, result.output
    assert key not in result.output
    assert "Logged in with API key" in result.output
    assert json.loads(path.read_text())["api_key"] == key
    assert path.stat().st_mode & 0o777 == 0o600


def test_api_key_rejected_or_network_error_does_not_save(monkeypatch, tmp_path):
    path = tmp_path / "credentials.json"
    monkeypatch.setattr(LoginStore, "from_settings", lambda: LoginStore(path))
    key = "fake-api-key-9876"
    for error in (
        InvalidAPIKeyError("Invalid API key"),
        CloudAPIError("Could not reach the cloud API"),
    ):

        async def fail(self, error=error):
            raise error

        monkeypatch.setattr(api_keys.ApiKeys, "validate", fail)
        result = CliRunner().invoke(cli, ["account", "login", "--api-key", key])
        assert result.exit_code == 1
        assert str(error) in result.output
        assert key not in result.output
        assert not path.exists()


def test_api_key_status_logout_and_switching(monkeypatch, tmp_path):
    from mobilerun.clients.local.login_store import LoginStore
    from mobilerun.core.workspace import Workspace
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setattr(
        Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner", user_id="user", auth_method="api_key"
            )
        ),
    )

    path = tmp_path / "credentials" / "mobilerun-cloud.json"
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("MOBILERUN_API_KEY", raising=False)
    monkeypatch.setattr(api_keys.ApiKeys, "validate", AsyncMock())
    key = "fake-api-key-9876"
    LoginStore.from_settings().save(
        {"access_token": "old-token", "auth_url": "https://example.test"}
    )
    runner = CliRunner()
    result = runner.invoke(cli, ["account", "login", "--api-key", key])
    assert result.exit_code == 0, result.output
    saved = json.loads(path.read_text())
    assert saved["api_key"] == key and saved["auth_type"] == "api_key"
    assert saved["saved_at"] and "access_token" not in saved and "auth_url" not in saved
    assert LoginStore.from_settings().resolve_api_key() == SecretStr(key)
    result = runner.invoke(cli, ["account", "status"])
    assert "API key login (saved) …9876" in result.output
    assert key not in result.output
    result = runner.invoke(cli, ["account", "status", "--json"])
    output = json.loads(result.output)
    assert output["source"] == "saved"
    assert "scope" not in output and "expires_at" not in output
    assert output["api_key_hint"] == "…9876"
    assert key not in result.output
    monkeypatch.setenv("MOBILERUN_API_KEY", "env-key-1234")
    result = runner.invoke(cli, ["account", "status"])
    assert "API key login (environment) …1234" in result.output
    assert "env-key-1234" not in result.output
    result = runner.invoke(cli, ["account", "logout"])
    assert "still set" in result.output and not path.exists()
    assert "env-key-1234" not in result.output
    monkeypatch.delenv("MOBILERUN_API_KEY")
    LoginStore.from_settings().save({"api_key": key, "auth_type": "api_key"})
    LoginStore.from_settings().save(
        {"access_token": "new-token", "auth_url": "https://example.test"}
    )
    assert json.loads(path.read_text()) == {
        "access_token": "new-token",
        "auth_url": "https://example.test",
    }


@pytest.mark.parametrize(("key", "hint"), [("1234a1b2", "…a1b2"), ("123a1b2", None)])
def test_account_status_environment_hint_in_json(monkeypatch, key, hint):
    from mobilerun.core.workspace import Workspace
    from mobilerun.models import WorkspaceInfo

    monkeypatch.setenv("MOBILERUN_API_KEY", key)
    monkeypatch.setattr(
        Workspace,
        "info",
        AsyncMock(
            return_value=WorkspaceInfo(
                owner_id="owner", user_id="user", auth_method="api_key"
            )
        ),
    )
    result = CliRunner().invoke(cli, ["account", "status", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["source"] == "environment"
    if hint is None:
        assert "api_key_hint" not in payload
    else:
        assert payload["api_key_hint"] == hint
    assert key not in result.output


@pytest.mark.parametrize("option", ["--client-id", "--auth-url"])
def test_api_key_conflicts_with_device_options(option):
    key = "fake-api-key-9876"
    result = CliRunner().invoke(
        cli, ["account", "login", "--api-key", key, option, "example"]
    )
    assert result.exit_code != 0
    assert "cannot be combined" in result.output
    assert key not in result.output


def test_login_reports_optional_browser_and_session_failures(monkeypatch, tmp_path):
    import webbrowser
    from importlib import import_module
    from unittest.mock import Mock

    warning = Mock()
    monkeypatch.setattr(
        import_module("mobilerun.cli.auth.login").logger, "warning", warning
    )
    code = SimpleNamespace(
        verification_uri="https://example.test",
        user_code="ABCD",
        verification_uri_complete="https://example.test/verify",
        expires_in=60,
    )
    monkeypatch.setattr(
        DeviceAuthorization, "request_code", AsyncMock(return_value=code)
    )
    monkeypatch.setattr(
        DeviceAuthorization,
        "poll_credential",
        AsyncMock(
            return_value=DeviceToken(SecretStr("placeholder"), False, None, None)
        ),
    )
    monkeypatch.setattr(LoginStore, "save", lambda *args: tmp_path / "auth.json")
    monkeypatch.setattr(
        DeviceAuthorization,
        "fetch_session",
        AsyncMock(side_effect=CloudAPIError("unavailable")),
    )
    monkeypatch.setattr(
        webbrowser, "open", lambda url: (_ for _ in ()).throw(OSError("unavailable"))
    )
    result = CliRunner().invoke(cli, ["account", "login"])
    assert result.exit_code == 0
    assert warning.call_count == 2


def test_root_menu_matches_help_without_loading_agent():
    code = """
import sys
import click
from mobilerun.cli.app import cli
ctx = click.Context(cli)
names = [choice.value for choice in cli.menu_choices(ctx)]
assert names == cli.list_commands(ctx)
assert {"account", "credentials"} <= set(names)
assert "agent" in names
assert not any(x.startswith(("mobilerun.agents", "mobilerun_agents")) for x in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_vault_list_json_never_outputs_values(monkeypatch):
    class Vault(FakeVault):
        async def list(self, package=None):
            return [{"package": "app", "name": "work", "fields": ["password"]}]

    monkeypatch.setattr(group, "VaultStore", Vault)
    result = CliRunner().invoke(cli, ["credentials", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)[0]["fields"] == ["password"]


def test_save_json_stdin_and_overwrite_confirmation(monkeypatch):
    calls = []

    class Vault(FakeVault):
        async def list(self, package=None):
            return [{"package": "app", "name": "work", "fields": ["password"]}]

        async def save(self, package, name, fields):
            calls.append(fields)

    monkeypatch.setattr(group, "VaultStore", Vault)
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["credentials", "save", "app", "work", "--from-json", "-"],
        input='{"password":"private-value"}\nno\n',
    )
    assert not calls
    assert "private-value" not in result.output


def test_save_prompts_hidden_and_delete_confirmation(monkeypatch):
    calls = []

    class Vault(FakeVault):
        async def list(self, package=None):
            return []

        async def save(self, package, name, fields):
            calls.append(fields)

        async def delete(self, *args):
            calls.append(args)

    monkeypatch.setattr(group, "VaultStore", Vault)

    def prompt(*args, **kwargs):
        calls.append(kwargs)
        return "private-value"

    monkeypatch.setattr(group.click, "prompt", prompt)
    runner = CliRunner()
    result = runner.invoke(
        cli, ["credentials", "save", "app", "work", "--field", "password"]
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["hide_input"] is True
    assert "private-value" not in result.output
    result = runner.invoke(cli, ["credentials", "delete", "app", "work"], input="n\n")
    assert len(calls) == 2


def test_json_stdin_and_interactive_update_pickers(monkeypatch):
    calls = []

    class Vault(FakeVault):
        async def list(self, package=None):
            return [{"package": "app", "name": "work", "fields": ["password"]}]

        async def save(self, *args):
            calls.append(args)

        async def update(self, *args):
            calls.append(args)

    monkeypatch.setattr(group, "VaultStore", Vault)
    monkeypatch.setattr(group, "is_interactive", lambda: True)
    monkeypatch.setattr(group, "select_prompt", lambda label, choices: choices[0].value)
    monkeypatch.setattr(group.click, "prompt", lambda *args, **kwargs: "hidden-value")
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["credentials", "save", "app", "new", "--from-json", "-"],
        input='{"password":"hidden-value"}',
    )
    assert result.exit_code == 0, result.output
    assert calls[0] == ("app", "new", {"password": "hidden-value"})
    assert "hidden-value" not in result.output
    result = runner.invoke(cli, ["credentials", "update"])
    assert result.exit_code == 0, result.output
    assert calls[1] == ("app", "work", "password", "hidden-value")
    assert "hidden-value" not in result.output


def test_interactive_delete_offers_field_picker(monkeypatch):
    calls = []

    class Vault(FakeVault):
        async def list(self, package=None):
            return [{"package": "app", "name": "work", "fields": ["password"]}]

        async def delete(self, *args):
            calls.append(args)

    monkeypatch.setattr(group, "VaultStore", Vault)
    monkeypatch.setattr(group, "is_interactive", lambda: True)
    monkeypatch.setattr(
        group,
        "select_prompt",
        lambda label, choices: next(c.value for c in choices if c.value == "password"),
    )
    monkeypatch.setattr(group, "confirm_prompt", lambda label, *, default: True)
    result = CliRunner().invoke(cli, ["credentials", "delete", "app", "work"])
    assert result.exit_code == 0, result.output
    assert calls == [("app", "work", "password")]


def test_update_stdin_never_echoes_value(monkeypatch):
    calls = []

    class Vault(FakeVault):
        async def update(self, *args):
            calls.append(args)

    monkeypatch.setattr(group, "VaultStore", Vault)
    result = CliRunner().invoke(
        cli,
        ["credentials", "update", "app", "work", "password", "--stdin"],
        input="private-value\n",
    )
    assert result.exit_code == 0, result.output
    assert calls == [("app", "work", "password", "private-value")]
    assert "private-value" not in result.output


def test_credential_confirmations_default_abort_and_yes(monkeypatch):
    calls = []
    prompts = []

    class Vault(FakeVault):
        async def list(self, package=None):
            return [{"package": "app", "name": "work", "fields": ["password"]}]

        async def save(self, *args):
            calls.append(("save", args))

        async def delete(self, *args):
            calls.append(("delete", args))

    monkeypatch.setattr(group, "VaultStore", Vault)
    monkeypatch.setattr(group, "is_interactive", lambda: True)
    monkeypatch.setattr(
        group,
        "confirm_prompt",
        lambda message, **kw: prompts.append((message, kw, sys.stdout is sys.stderr))
        or False,
    )
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["credentials", "save", "app", "work", "--from-json", "-"],
        input='{"password":"secret"}',
    )
    assert result.exit_code != 0
    result = runner.invoke(cli, ["credentials", "delete", "app", "work", "password"])
    assert result.exit_code != 0
    assert calls == []
    assert len(prompts) == 2
    assert all(item[1] == {"default": False} and item[2] for item in prompts)
    result = runner.invoke(
        cli, ["credentials", "delete", "app", "work", "password", "--yes"]
    )
    assert result.exit_code == 0, result.output
    assert len(prompts) == 2
    assert calls[0][0] == "delete"


def test_credential_delete_noninteractive_does_not_read_stdin(monkeypatch):
    monkeypatch.setattr(group, "is_interactive", lambda: False)
    monkeypatch.setattr(
        group,
        "confirm_prompt",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError()),
    )
    result = CliRunner().invoke(
        cli, ["credentials", "delete", "app", "work", "password"], input="y\n"
    )
    assert result.exit_code != 0


def test_mixed_tty_rejects_credential_overwrite_and_delete(monkeypatch):
    calls = []

    class Vault(FakeVault):
        async def list(self, package=None):
            return [{"package": "app", "name": "work", "fields": ["password"]}]

        async def save(self, *args):
            calls.append("save")

        async def delete(self, *args):
            calls.append("delete")

    prompts = []
    monkeypatch.setattr(group, "VaultStore", Vault)
    monkeypatch.setattr(group, "is_interactive", lambda: sys.stdout is sys.stderr)
    monkeypatch.setattr(
        group, "confirm_prompt", lambda *args, **kwargs: prompts.append(True) or True
    )
    runner = CliRunner()
    save = runner.invoke(
        cli,
        ["credentials", "save", "app", "work", "--from-json", "-"],
        input='{"password":"secret"}',
    )
    delete = runner.invoke(cli, ["credentials", "delete", "app", "work", "password"])
    assert save.exit_code != 0
    assert delete.exit_code != 0
    assert calls == []
    assert prompts == []


def test_local_file_create_save_preserve_and_restrict(tmp_path):
    path = tmp_path / "private" / "credentials.yaml"
    vault = LocalCredentialStore(path)
    asyncio.run(vault.save("app", "work", {"password": "secret"}))
    asyncio.run(vault.save("other", "home", {"username": "user"}))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert len(asyncio.run(LocalCredentialStore(path).list())) == 2
    asyncio.run(vault.update("app", "work", "password", "new"))
    asyncio.run(vault.delete("other", "home"))
    assert asyncio.run(LocalCredentialStore(path).list()) == [
        {"package": "app", "name": "work", "fields": ["password"]}
    ]


def test_local_file_rejects_loose_permissions(tmp_path):
    path = tmp_path / "credentials.yaml"
    path.write_text("{}")
    path.chmod(0o644)
    with pytest.raises(PermissionError, match="chmod 600"):
        LocalCredentialStore(path).credentials()


def test_local_cli_and_merged_list(tmp_path, monkeypatch):
    path = tmp_path / "credentials.yaml"
    monkeypatch.setattr(
        group,
        "get_settings",
        lambda: SimpleNamespace(
            local_credentials_path=path, MOBILERUN_CREDENTIALS_FILE=path
        ),
    )

    class Vault(FakeVault):
        async def list(self, package=None):
            return [{"package": "cloud.app", "name": "cloud", "fields": ["password"]}]

    monkeypatch.setattr(group, "VaultStore", Vault)
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["credentials", "save", "local.app", "work", "--local", "--from-json", "-"],
        input='{"password":"hidden-value"}',
    )
    assert result.exit_code == 0, result.output
    assert "hidden-value" not in result.output
    result = runner.invoke(cli, ["credentials", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert {item["source"] for item in json.loads(result.output)} == {"vault", "local"}
    assert "hidden-value" not in result.output
    result = runner.invoke(cli, ["credentials", "path"])
    assert str(path) in result.output


def test_required_empty_prompt_cancels(monkeypatch):
    import click

    from mobilerun.cli.base import menu

    @click.command(cls=menu.PromptingCommand)
    @click.argument("value", required=True)
    def cmd(value):
        pass

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", lambda label: "")
    result = CliRunner().invoke(cmd, [])
    assert result.exit_code == 0
    assert "Cancelled." in result.output


def test_credential_table_sorted_and_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        group,
        "get_settings",
        lambda: SimpleNamespace(local_credentials_path=tmp_path / "missing"),
    )

    class Vault(FakeVault):
        async def list(self, package=None):
            return [
                {
                    "package": "z.app",
                    "name": "z",
                    "fields": ["password", "username"],
                    "source": "1password",
                },
                {"package": "a.app", "name": "a", "fields": ["email"]},
            ]

    monkeypatch.setattr(group, "VaultStore", Vault)
    result = CliRunner().invoke(cli, ["credentials", "list", "--vault"])
    assert result.exit_code == 0, result.output
    assert "Credentials · 2" in result.output
    assert result.output.index("a.app") < result.output.index("z.app")
    assert "username, password" in result.output
    assert "1password" in result.output


def test_vault_store_lists_names_with_provenance_and_given_package(monkeypatch):
    from mobilerun.cli.base.vault_store import VaultStore, _MetadataVault
    from mobilerun.models.credentials import VaultEntry, VaultField

    item = VaultEntry(
        "com-ubercab",
        "main",
        [VaultField("password", "private")],
        source="onepassword",
    )

    async def listed(*args, **kwargs):
        return [item]

    monkeypatch.setattr(_MetadataVault, "metadata", listed)
    monkeypatch.setattr(_MetadataVault, "package_metadata", listed)
    store = VaultStore()
    assert asyncio.run(store.list()) == [
        {
            "package": "com-ubercab",
            "name": "main",
            "fields": ["password"],
            "source": "1password",
        }
    ]
    (named,) = asyncio.run(store.list("com.ubercab"))
    assert named["package"] == "com.ubercab"
    assert "private" not in repr(named)


def test_local_flat_general_update_and_delete(tmp_path):
    path = tmp_path / "credentials.yaml"
    path.write_text("legacy: example\n")
    path.chmod(0o600)
    store = LocalCredentialStore(path)
    asyncio.run(store.update(None, "legacy", "password", "new"))
    assert asyncio.run(store.list()) == [
        {"package": None, "name": "legacy", "fields": ["password"]}
    ]
    asyncio.run(store.delete(None, "legacy"))
    assert asyncio.run(store.list()) == []


def test_interactive_save_picks_store_package_fields_and_default(tmp_path, monkeypatch):
    path = tmp_path / "credentials.yaml"
    monkeypatch.setattr(
        group, "get_settings", lambda: SimpleNamespace(local_credentials_path=path)
    )
    monkeypatch.setattr(group, "is_interactive", lambda: True)
    monkeypatch.setattr(group, "_installed_packages", lambda: ["com.device.app"])
    selections = iter(["local", "com.device.app"])
    monkeypatch.setattr(group, "select_prompt", lambda label, choices: next(selections))
    monkeypatch.setattr(
        group, "multi_select_prompt", lambda label, choices: ["password"]
    )
    monkeypatch.setattr(group, "text_prompt", lambda label, default=None: default)
    monkeypatch.setattr(group.click, "prompt", lambda label, hide_input: "hidden")
    result = CliRunner().invoke(cli, ["credentials", "save"])
    assert result.exit_code == 0, result.output
    assert "hidden" not in result.output
    assert asyncio.run(LocalCredentialStore(path).list()) == [
        {"package": "com.device.app", "name": "default", "fields": ["password"]}
    ]


def test_local_permission_error_shows_chmod_not_contents(tmp_path, monkeypatch):
    path = tmp_path / "credentials.yaml"
    path.write_text("login: private-value")
    path.chmod(0o644)
    monkeypatch.setattr(
        group, "get_settings", lambda: SimpleNamespace(local_credentials_path=path)
    )
    result = CliRunner().invoke(cli, ["credentials", "list", "--local"])
    assert result.exit_code != 0
    assert "chmod 600" in result.output
    assert "private-value" not in result.output


def test_atomic_write_failure_preserves_original(tmp_path, monkeypatch):
    from mobilerun.utils.credentials import private as private_files

    path = tmp_path / "credentials.yaml"
    store = LocalCredentialStore(path)
    asyncio.run(store.save("app", "work", {"password": "first"}))
    original = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(private_files.os, "replace", fail_replace)
    with pytest.raises(OSError):
        asyncio.run(store.save("other", "work", {"password": "second"}))
    assert path.read_bytes() == original
    assert list(tmp_path.glob(".credentials-*")) == []


def test_local_update_delete_and_filters(tmp_path, monkeypatch):
    path = tmp_path / "credentials.yaml"
    monkeypatch.setattr(
        group, "get_settings", lambda: SimpleNamespace(local_credentials_path=path)
    )
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["credentials", "save", "app", "name", "--local", "--from-json", "-"],
        input='{"password":"first-private"}',
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        cli,
        ["credentials", "update", "app", "name", "password", "--local", "--stdin"],
        input="second-private\n",
    )
    assert result.exit_code == 0, result.output
    assert "second-private" not in result.output
    result = runner.invoke(cli, ["credentials", "list", "--local", "--json"])
    assert json.loads(result.output) == [
        {"source": "local", "package": "app", "name": "name", "fields": ["password"]}
    ]
    assert "second-private" not in result.output
    result = runner.invoke(
        cli, ["credentials", "delete", "app", "name", "--local", "--yes"]
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(cli, ["credentials", "list", "--local"])
    assert "No credentials yet." in result.output


def test_concurrent_file_saves_do_not_lose_entries(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "credentials.yaml"
    original = LocalCredentialStore._read

    def slow_read(self):
        data = original(self)
        time.sleep(0.05)
        return data

    stores = [LocalCredentialStore(path), LocalCredentialStore(path)]
    monkeypatch.setattr(LocalCredentialStore, "_read", slow_read)

    def save(index):
        asyncio.run(stores[index].save("pkg", f"name{index}", {"password": "secret"}))

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(save, range(2)))
    assert len(asyncio.run(LocalCredentialStore(path).list())) == 2


@pytest.mark.parametrize("private_temp", [False, True])
def test_windows_credentials_require_private_temp(tmp_path, monkeypatch, private_temp):
    from mobilerun.utils.credentials import private as private_files

    windows = SimpleNamespace(**vars(os))
    windows.name = "nt"
    vars(windows).pop("fchmod", None)
    monkeypatch.setattr(credential_store, "os", windows)
    monkeypatch.setattr(private_files, "os", windows)
    created = []

    def private_file(parent):
        created.append(parent)
        if not private_temp:
            raise PermissionError("owner-only DACL unavailable")
        return private_files.tempfile.mkstemp(dir=parent)

    monkeypatch.setattr(private_files, "_windows_private_temp", private_file)
    path = tmp_path / "credentials.yaml"
    store = LocalCredentialStore(path)
    if not private_temp:
        with pytest.raises(PermissionError, match="DACL"):
            asyncio.run(store.save("pkg", "login", {"password": "first"}))
        assert created == [tmp_path] and not path.exists()
        return
    asyncio.run(store.save("pkg", "login", {"password": "first"}))
    path.chmod(0o666)  # Windows stat permissions do not represent ACLs.
    asyncio.run(store.update("pkg", "login", "password", "second"))
    assert store._read()["pkg"]["login"] == {"password": "second"}
    assert created == [tmp_path, tmp_path]


@pytest.mark.skipif(os.name != "nt", reason="requires Windows DACL APIs")
def test_native_windows_shared_directory_does_not_expose_temp(tmp_path):
    from mobilerun.utils.credentials import private as private_files

    shared = tmp_path / "shared"
    shared.mkdir()
    subprocess.run(
        ["icacls.exe", str(shared), "/grant", "*S-1-1-0:(OI)(CI)R"],
        check=True,
        capture_output=True,
    )
    fd, path = private_files._windows_private_temp(shared)
    os.close(fd)
    inspected = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$ErrorActionPreference = 'Stop'; $acl = Get-Acl -LiteralPath $env:MOBILERUN_TEST_TEMP; "
            "$acl.AreAccessRulesProtected; "
            "$acl.GetAccessRules($true,$true,[System.Security.Principal.SecurityIdentifier]) | "
            "ForEach-Object { $_.IdentityReference.Value }",
        ],
        env=dict(os.environ, MOBILERUN_TEST_TEMP=path),
        capture_output=True,
        check=True,
        text=True,
    )
    assert inspected.stdout.splitlines() == ["True", "S-1-3-4"]


def test_installed_package_picker_uses_cli_connection_seam(monkeypatch):
    from mobilerun.config.loader import ConfigLoader

    driver = FakeDriver(apps=[{"package": "com.device.app"}])
    device = fake_device(driver=driver)
    connect = AsyncMock(return_value=device)
    config = SimpleNamespace(
        device=SimpleNamespace(
            serial="test-serial", use_tcp=True, portal_mode="disabled"
        )
    )
    close = AsyncMock(wraps=device.aclose)
    monkeypatch.setattr(device, "aclose", close)
    monkeypatch.setattr(ConfigLoader, "load", lambda _: config)
    monkeypatch.setattr("mobilerun_core.LocalDevices.get", connect)
    assert group._installed_packages() == ["com.device.app"]
    connect.assert_awaited_once_with(
        "test-serial",
        backend="local-android-adb",
        use_tcp=True,
        portal_mode="disabled",
    )
    close.assert_awaited_once()


@pytest.mark.parametrize(
    "args,expected",
    [
        (
            ["update", "com.example.app", "missing", "password", "--stdin"],
            "Credential 'missing' in package 'com.example.app' was not found.",
        ),
        (
            ["update", "com.example.app", "login", "username", "--stdin"],
            "Field 'username' was not found in credential 'login' in package 'com.example.app'.",
        ),
        (
            ["delete", "com.example.app", "missing", "--yes"],
            "Credential 'missing' in package 'com.example.app' was not found.",
        ),
        (
            ["delete", "com.example.app", "login", "username", "--yes"],
            "Field 'username' was not found in credential 'login' in package 'com.example.app'.",
        ),
    ],
)
def test_local_missing_credential_or_field(tmp_path, monkeypatch, args, expected):
    path = tmp_path / "credentials.yaml"
    path.write_text("com.example.app: {login: {password: stored-test-value}}\n")
    path.chmod(0o600)
    monkeypatch.setattr(
        group, "get_settings", lambda: SimpleNamespace(local_credentials_path=path)
    )

    result = CliRunner().invoke(
        cli, ["credentials", *args, "--local"], input="supplied-test-value\n"
    )

    assert result.exit_code == 1
    assert result.stderr == f"Error: {expected}\n"
    assert "stored-test-value" not in result.output
    assert "supplied-test-value" not in result.output


@pytest.mark.parametrize(
    "contents,expected",
    [
        ("[stored-test-value]", "Credentials file must contain a mapping"),
        ("[stored-test-value", "Invalid credentials file format"),
    ],
)
def test_local_invalid_file_hides_contents(tmp_path, monkeypatch, contents, expected):
    path = tmp_path / "credentials.yaml"
    path.write_text(contents)
    path.chmod(0o600)
    monkeypatch.setattr(
        group, "get_settings", lambda: SimpleNamespace(local_credentials_path=path)
    )

    result = CliRunner().invoke(cli, ["credentials", "list", "--local"])

    assert result.exit_code == 1
    assert result.stderr == f"Error: {expected}\n"
    assert "stored-test-value" not in result.output


def test_local_save_explains_flat_credential_conflict(tmp_path, monkeypatch):
    path = tmp_path / "credentials.yaml"
    path.write_text("com.example.app: stored-test-value")
    path.chmod(0o600)
    monkeypatch.setattr(
        group, "get_settings", lambda: SimpleNamespace(local_credentials_path=path)
    )

    result = CliRunner().invoke(
        cli,
        [
            "credentials",
            "save",
            "com.example.app",
            "login",
            "--local",
            "--from-json",
            "-",
        ],
        input='{"password": "supplied-test-value"}',
    )

    assert result.exit_code == 1
    assert result.stderr == (
        "Error: Package 'com.example.app' conflicts with a flat credential of the same name.\n"
    )
    assert "stored-test-value" not in result.output
    assert "supplied-test-value" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["update", "com.example.app", "login", "password", "--stdin"],
        ["delete", "com.example.app", "login", "--yes"],
    ],
)
def test_local_edit_treats_flat_credential_as_missing_package(
    tmp_path, monkeypatch, args
):
    path = tmp_path / "credentials.yaml"
    path.write_text("com.example.app: stored-login-secret\n")
    path.chmod(0o600)
    monkeypatch.setattr(
        group, "get_settings", lambda: SimpleNamespace(local_credentials_path=path)
    )

    result = CliRunner().invoke(
        cli, ["credentials", *args, "--local"], input="supplied-test-value\n"
    )

    assert result.exit_code == 1
    assert result.stderr == (
        "Error: Credential 'login' in package 'com.example.app' was not found.\n"
    )
    assert path.read_text() == "com.example.app: stored-login-secret\n"
