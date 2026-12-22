"""Account login, credential commands and private file storage."""

import asyncio
import importlib
import json
import os
import stat
import subprocess
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, create_autospec

import httpx
import pytest
from click.testing import CliRunner
from mobilerun_core.resources.credentials import CloudCredentials, CredentialPackages
from mobilerun_sdk import APIConnectionError, AuthenticationError
from pydantic import SecretStr

import mobilerun.cli.credentials as group
from mobilerun.cli.app import cli
from mobilerun.clients.cloud.resources import api_keys
from mobilerun.clients.cloud.transport.device_flow import DeviceAuthorization
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.core.credentials import file as credential_file
from mobilerun.core.credentials.file import FileCredentials
from tests.support.async_listing import listing_mock


@pytest.fixture
def vault(monkeypatch):
    handle = create_autospec(CloudCredentials, instance=True, spec_set=True)
    account = create_autospec(CredentialPackages, instance=True, spec_set=True)
    account.list = listing_mock()
    account.connect.return_value = handle
    account.upsert.return_value = handle

    @asynccontextmanager
    async def session():
        yield SimpleNamespace(credentials=account)

    monkeypatch.setattr(group, "AsyncMobilerun", session)
    return account


def vault_entry(package="app", name="work", fields=("password",), source=None):
    return SimpleNamespace(
        package_name=package,
        entries=[SimpleNamespace(credential_name=name, fields=fields, source=source)],
        aclose=AsyncMock(),
    )


def mock_workspace(monkeypatch, info):
    @asynccontextmanager
    async def session():
        yield SimpleNamespace(
            workspace=SimpleNamespace(info=AsyncMock(return_value=info))
        )

    monkeypatch.setattr("mobilerun.cli.auth.status.AsyncMobilerun", session)


@pytest.mark.parametrize(
    "state,expected",
    [(True, "Logged out."), (False, "Not logged in.")],
    ids=["logged-in", "logged-out"],
)
def test_logout_states(no_cloud_login, state, expected):
    if state:
        LoginStore.from_settings().save({"access_token": "placeholder"})
    result = CliRunner().invoke(cli, ["account", "logout"])
    assert result.exit_code == 0
    assert expected in result.output


def test_status_states(monkeypatch, no_cloud_login):
    from mobilerun_core.models.workspace_info import WorkspaceInfo

    mock_workspace(
        monkeypatch,
        WorkspaceInfo(owner_id="owner", user_id="123", auth_method="session"),
    )
    result = CliRunner().invoke(cli, ["account", "status"])
    assert result.exit_code != 0
    assert "Not logged in" in result.output
    LoginStore.from_settings().save({"access_token": "placeholder"})
    monkeypatch.setattr(
        DeviceAuthorization,
        "fetch_session",
        AsyncMock(return_value={"user": {"email": "tester@example.test", "id": "123"}}),
    )
    result = CliRunner().invoke(cli, ["account", "status"])
    assert result.exit_code == 0
    assert "tester@example.test" in result.output


def test_login_auth_url_option_and_environment(monkeypatch, no_cloud_login):
    calls = []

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
        DeviceAuthorization, "poll_token", AsyncMock(return_value="placeholder")
    )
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


def test_api_key_login_validates_and_saves_privately(monkeypatch, no_cloud_login):
    key = "fake-api-key-9876"
    path = LoginStore.from_settings().path
    monkeypatch.setattr(api_keys.ApiKeys, "validate", AsyncMock())
    result = CliRunner().invoke(cli, ["account", "login", "--api-key", key])
    assert result.exit_code == 0, result.output
    assert key not in result.output
    assert "Logged in with API key" in result.output
    assert json.loads(path.read_text())["api_key"] == key
    assert path.stat().st_mode & 0o777 == 0o600


def test_account_login_authenticates_next_cloud_command_without_key_env(
    monkeypatch, tmp_path
):
    from mobilerun_core.config.settings import get_settings as get_core_settings

    key = "fake-saved-api-key"
    monkeypatch.setattr(api_keys.ApiKeys, "validate", AsyncMock())

    def respond(request):
        assert request.url.host == "api.mobilerun.ai"
        assert request.headers["authorization"] == f"Bearer {key}"
        return httpx.Response(
            200, json={"ownerId": "owner", "userId": "user", "authMethod": "api_key"}
        )

    def offline_http(**kwargs):
        return httpx.AsyncClient(**kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr("mobilerun_sdk.DefaultAsyncHttpxClient", offline_http)
    # Simulate settings first read by an earlier command in the same process.
    get_core_settings.cache_clear()
    get_core_settings()
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path / "profile"))
    try:
        runner = CliRunner()
        login = runner.invoke(cli, ["account", "login", "--api-key", key])
        assert login.exit_code == 0, login.output
        result = runner.invoke(cli, ["account", "status", "--json"])
        assert result.exit_code == 0, result.exception
        payload = json.loads(result.stdout)
        assert payload["source"] == "saved"
        assert payload["workspace"]["owner_id"] == "owner"
        assert key not in result.output
    finally:
        get_core_settings.cache_clear()


def test_api_key_rejected_or_network_error_does_not_save(monkeypatch, no_cloud_login):
    path = LoginStore.from_settings().path
    key = "fake-api-key-9876"
    for error in (
        AuthenticationError(
            "Invalid API key",
            response=httpx.Response(
                401, request=httpx.Request("GET", "https://example.test")
            ),
            body=None,
        ),
        APIConnectionError(request=httpx.Request("GET", "https://example.test")),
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
    from mobilerun_core.models.workspace_info import WorkspaceInfo

    from mobilerun.clients.local.login_store import LoginStore

    mock_workspace(
        monkeypatch,
        WorkspaceInfo(owner_id="owner", user_id="user", auth_method="api_key"),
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
    from mobilerun_core.models.workspace_info import WorkspaceInfo

    monkeypatch.setenv("MOBILERUN_API_KEY", key)
    mock_workspace(
        monkeypatch,
        WorkspaceInfo(owner_id="owner", user_id="user", auth_method="api_key"),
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


def test_login_reports_optional_browser_and_session_failures(
    monkeypatch, no_cloud_login
):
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
        DeviceAuthorization, "poll_token", AsyncMock(return_value="placeholder")
    )
    monkeypatch.setattr(
        DeviceAuthorization,
        "fetch_session",
        AsyncMock(
            side_effect=APIConnectionError(
                request=httpx.Request("GET", "https://example.test")
            )
        ),
    )
    monkeypatch.setattr(
        webbrowser, "open", lambda url: (_ for _ in ()).throw(OSError("unavailable"))
    )
    result = CliRunner().invoke(cli, ["account", "login"])
    assert result.exit_code == 0
    assert warning.call_count == 2


def test_vault_list_json_never_outputs_values(vault):
    vault.list.return_value = [vault_entry()]
    result = CliRunner().invoke(cli, ["credentials", "list", "--json", "--vault"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == [
        {"source": "vault", "package": "app", "name": "work", "fields": ["password"]}
    ]


@pytest.mark.parametrize("action", ["save", "update"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "error"])
def test_vault_write_never_echoes_stdin(vault, action, fail):
    secret = "private-value"
    if action == "save":
        write = vault.upsert
        args, stdin = ["--from-json", "-"], json.dumps({"password": secret})
        expected = ("app", "work", {"password": secret})
    else:
        write = vault.connect.return_value.update
        args, stdin = ["password", "--stdin"], f"{secret}\n"
        expected = ("work", "password", secret)
    if fail:
        write.side_effect = PermissionError("vault unavailable")
    result = CliRunner().invoke(
        cli, ["--debug", "credentials", action, "app", "work", *args], input=stdin
    )
    assert result.exit_code == int(fail), result.output
    write.assert_awaited_once_with(*expected)
    assert secret not in result.output


@pytest.mark.parametrize("action", ["update", "delete"])
def test_vault_mutation_picks_saved_field(monkeypatch, vault, action):
    vault.list.return_value = [vault_entry()]
    monkeypatch.setattr(group, "is_interactive", lambda: True)
    monkeypatch.setattr(
        group,
        "select_prompt",
        lambda label, choices: next(c.value for c in choices if c.value != "__all__"),
    )
    monkeypatch.setattr(group, "confirm_prompt", lambda label, *, default: True)
    prompt = Mock(return_value="hidden-value")
    monkeypatch.setattr(group.click, "prompt", prompt)
    result = CliRunner().invoke(cli, ["credentials", action])
    assert result.exit_code == 0, result.output
    vault.connect.assert_awaited_once_with("app")
    if action == "update":
        vault.connect.return_value.update.assert_awaited_once_with(
            "work", "password", "hidden-value"
        )
        assert prompt.call_args.kwargs["hide_input"] is True
        assert "hidden-value" not in result.output
    else:
        vault.connect.return_value.delete.assert_awaited_once_with("work", "password")


@pytest.mark.parametrize("action", ["save", "delete"], ids=["overwrite", "delete"])
def test_credentials_require_explicit_consent(monkeypatch, vault, action):
    vault.list.return_value = [vault_entry()]
    operation = vault.upsert if action == "save" else vault.connect.return_value.delete
    args = ["--from-json", "-"] if action == "save" else ["password"]
    stdin = '{"password":"private-value"}' if action == "save" else "yes\n"
    runner = CliRunner()
    argv = ["credentials", action, "app", "work", *args]
    interactive = False
    monkeypatch.setattr(
        group, "is_interactive", lambda: interactive or sys.stdout is sys.stderr
    )

    accepted = False

    def confirm(message, *, default):
        assert default is False and sys.stdout is sys.stderr
        return accepted

    prompt = Mock(side_effect=confirm)
    monkeypatch.setattr(group, "confirm_prompt", prompt)
    refused = runner.invoke(cli, argv, input=stdin)
    assert refused.exit_code == 130
    prompt.assert_not_called()
    operation.assert_not_awaited()

    interactive = True
    declined = runner.invoke(cli, argv, input=stdin)
    assert declined.exit_code != 0 and "private-value" not in declined.output
    prompt.assert_called_once()
    operation.assert_not_awaited()

    accepted = True
    result = runner.invoke(
        cli, [*argv, *(["--yes"] if action == "delete" else [])], input=stdin
    )
    assert result.exit_code == 0, result.output
    assert prompt.call_count == (1 if action == "delete" else 2)
    operation.assert_awaited_once()


def test_credential_table_sorted_and_sources(tmp_path, monkeypatch, vault):
    monkeypatch.setattr(
        group,
        "get_settings",
        lambda: SimpleNamespace(local_credentials_path=tmp_path / "missing"),
    )

    vault.list.return_value = [
        vault_entry("z.app", "z", ("password", "username"), "onepassword"),
        vault_entry("a.app", "a", ("email",)),
    ]
    result = CliRunner().invoke(cli, ["credentials", "list", "--vault"])
    assert result.exit_code == 0, result.output
    assert "Credentials · 2" in result.output
    assert result.output.index("a.app") < result.output.index("z.app")
    assert "username, password" in result.output
    assert "1password" in result.output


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
    assert [
        {"package": c.package, "name": c.name, "fields": list(c.fields)}
        for c in FileCredentials(path)._credentials
    ] == [{"package": "com.device.app", "name": "default", "fields": ["password"]}]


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
    store = FileCredentials(path)
    asyncio.run(store.save("app", "work", {"password": "first"}))
    original = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(private_files.os, "replace", fail_replace)
    with pytest.raises(OSError):
        asyncio.run(store.save("other", "work", {"password": "second"}))
    assert path.read_bytes() == original
    assert list(tmp_path.glob(".credentials-*")) == []


def test_local_credential_lifecycle_and_combined_listing(tmp_path, monkeypatch, vault):
    path = tmp_path / "private" / "credentials.yaml"
    vault.list.return_value = [vault_entry("cloud.app", "cloud")]
    monkeypatch.setattr(
        group,
        "get_settings",
        lambda: SimpleNamespace(
            local_credentials_path=path, MOBILERUN_CREDENTIALS_FILE=path
        ),
    )
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["credentials", "save", "app", "name", "--local", "--from-json", "-"],
        input='{"password":"first-private"}',
    )
    assert result.exit_code == 0, result.output
    assert "first-private" not in result.output
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert str(path) in runner.invoke(cli, ["credentials", "path"]).output
    result = runner.invoke(
        cli,
        ["credentials", "update", "app", "name", "password", "--local", "--stdin"],
        input="second-private\n",
    )
    assert result.exit_code == 0, result.output
    assert "second-private" not in result.output
    combined = runner.invoke(cli, ["credentials", "list", "--json"])
    assert combined.exit_code == 0, combined.output
    assert {row["source"] for row in json.loads(combined.stdout)} == {"vault", "local"}
    assert "second-private" not in combined.output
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


@pytest.mark.skipif(credential_file.fcntl is None, reason="requires POSIX file locks")
def test_concurrent_file_saves_do_not_lose_entries(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = tmp_path / "credentials.yaml"
    stores = [FileCredentials(path), FileCredentials(path)]
    first_read, second_lock = Event(), Event()
    original_read = stores[0]._read
    original_lock = stores[1]._locked

    def first_read_while_locked():
        value = original_read()
        first_read.set()
        assert second_lock.wait(timeout=2)
        return value

    def second_lock_attempt():
        assert first_read.wait(timeout=2)
        second_lock.set()
        return original_lock()

    monkeypatch.setattr(stores[0], "_read", first_read_while_locked)
    monkeypatch.setattr(stores[1], "_locked", second_lock_attempt)

    def save(index):
        asyncio.run(stores[index].save("pkg", f"name{index}", {"password": "secret"}))

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(save, range(2)))
    assert {entry.credential_name for entry in FileCredentials(path).entries} == {
        "name0",
        "name1",
    }


@pytest.mark.parametrize("private_temp", [False, True])
def test_windows_credentials_require_private_temp(tmp_path, monkeypatch, private_temp):
    from mobilerun.utils.credentials import private as private_files

    windows = SimpleNamespace(**vars(os))
    windows.name = "nt"
    vars(windows).pop("fchmod", None)
    monkeypatch.setattr(credential_file, "os", windows)
    monkeypatch.setattr(private_files, "os", windows)
    created = []

    def private_file(parent):
        created.append(parent)
        if not private_temp:
            raise PermissionError("owner-only DACL unavailable")
        return private_files.tempfile.mkstemp(dir=parent)

    monkeypatch.setattr(private_files, "_windows_private_temp", private_file)
    path = tmp_path / "credentials.yaml"
    store = credential_file.FileCredentials(path)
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


def test_cloud_credential_errors_propagate(monkeypatch):
    from contextlib import asynccontextmanager

    from mobilerun.cli import credentials

    error = RuntimeError("SDK failure")

    @asynccontextmanager
    async def session():
        yield object()

    async def cloud_call(run):
        raise error

    monkeypatch.setattr(credentials, "AsyncMobilerun", session)
    with pytest.raises(RuntimeError) as caught:
        credentials._run(None, cloud_call, False)
    assert caught.value is error
