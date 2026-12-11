"""Environment settings are read on demand."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config import settings
from mobilerun.config.user_config import MobileConfig


@pytest.mark.parametrize("value", ["invalid-billing-canary", ""])
def test_obsolete_billing_environment_does_not_prevent_startup(monkeypatch, value):
    monkeypatch.setenv("MOBILERUN_BILLING", value)
    assert settings.get_settings().MOBILERUN_WEBHOOK_PAGE_SIZE > 0


@pytest.mark.parametrize(
    ("name", "default", "override", "invalid"),
    [
        ("MOBILERUN_WEBHOOK_PAGE_SIZE", 100, 1, ("0", "101")),
        ("MOBILERUN_WEBHOOK_PING_TIMEOUT", 15.0, 60.0, ("0", "60.1")),
    ],
)
def test_webhook_settings(monkeypatch, name, default, override, invalid):
    monkeypatch.delenv(name, raising=False)
    assert getattr(settings.get_settings(), name) == default
    monkeypatch.setenv(name, str(override))
    configured = getattr(settings.get_settings(), name)
    assert type(configured) is type(override)
    assert configured == override
    for value in invalid:
        monkeypatch.setenv(name, value)
        with pytest.raises(ValidationError) as error:
            settings.get_settings()
        assert [detail["loc"] for detail in error.value.errors()] == [(name,)]


def test_factories_return_fresh_snapshots(monkeypatch):
    monkeypatch.setenv("MOBILERUN_CONFIG", "first.yaml")
    old_settings = settings.get_settings()
    monkeypatch.setenv("MOBILERUN_CONFIG", "second.yaml")
    assert old_settings.MOBILERUN_CONFIG == "first.yaml"
    assert settings.get_settings().MOBILERUN_CONFIG == "second.yaml"


@pytest.mark.parametrize(
    "canonical,expected",
    [
        (None, "https://api.mobilerun.ai/v1"),
        ("", "https://api.mobilerun.ai/v1"),
        ("https://canonical.invalid", "https://canonical.invalid"),
    ],
)
def test_shared_cloud_base_url_ignores_cli_only_aliases(
    monkeypatch, canonical, expected
):
    monkeypatch.setenv("MOBILERUN_BASE_URL", "https://new.invalid")
    monkeypatch.setenv("MOBILERUN_API_BASE_URL", "https://legacy.invalid")
    if canonical is None:
        monkeypatch.delenv("MOBILERUN_CLOUD_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", canonical)
    assert settings.get_settings().MOBILERUN_CLOUD_BASE_URL == expected


def test_nonflag_empty_values_and_defaults(monkeypatch):
    for name in ("MOBILERUN_CONFIG", "MOBILERUN_AUTH_URL", "MOBILERUN_CLOUD_BASE_URL"):
        monkeypatch.setenv(name, "")
    snapshot = settings.get_settings()
    assert snapshot.MOBILERUN_CONFIG == ""
    assert snapshot.MOBILERUN_AUTH_URL == "https://cloud.mobilerun.ai/api/auth"
    assert snapshot.MOBILERUN_CLOUD_BASE_URL == "https://api.mobilerun.ai/v1"


def test_explicit_aliases_bypass_prefix_and_remain_case_sensitive(monkeypatch):
    monkeypatch.setenv("MOBILERUN_MOBILERUN_CONFIG", "doubly-prefixed-wrong")
    monkeypatch.setenv("MOBILERUN_CONFIG", "exact.yaml")
    monkeypatch.setenv("MOBILERUN_CLOUD_API_TIMEOUT", "14.5")
    snapshot = settings.get_settings()
    assert snapshot.MOBILERUN_CONFIG == "exact.yaml"
    assert snapshot.MOBILERUN_CLOUD_API_TIMEOUT == 14.5


def test_legacy_config_environment_variable_is_ignored(monkeypatch):
    monkeypatch.delenv("MOBILERUN_CONFIG", raising=False)
    monkeypatch.setenv("DROIDRUN_CONFIG", "legacy.yaml")
    assert settings.get_settings().MOBILERUN_CONFIG is None


def test_core_settings_are_case_sensitive_and_ignore_dotenv(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MOBILERUN_CONFIG", raising=False)
    monkeypatch.setenv("mobilerun_config", "lowercase.yaml")
    monkeypatch.setenv("UNRELATED_SETTING", "not valid")
    (tmp_path / ".env").write_text("MOBILERUN_CONFIG=dotenv.yaml\n")
    assert settings.Settings().MOBILERUN_CONFIG is None
    assert settings.get_settings().MOBILERUN_CONFIG is None


def test_device_auth_protocol_defaults():
    snapshot = settings.get_settings()
    assert snapshot.MOBILERUN_DEVICE_AUTH_REQUEST_TIMEOUT == 10.0
    assert snapshot.MOBILERUN_DEVICE_AUTH_MIN_POLL_INTERVAL == 5.0
    assert snapshot.MOBILERUN_DEVICE_AUTH_SLOW_DOWN_BUMP == 5.0


def test_prefixed_tunables_and_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_CLOUD_API_TIMEOUT", "23.5")
    monkeypatch.setenv("MOBILERUN_DEVICE_AUTH_REQUEST_TIMEOUT", "17")
    monkeypatch.setenv("MOBILERUN_DEVICE_AUTH_MIN_POLL_INTERVAL", "2")
    monkeypatch.setenv("MOBILERUN_DEVICE_AUTH_SLOW_DOWN_BUMP", "3")
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_APP_NAME", "not-the-app-name")
    snapshot = settings.get_settings()
    assert snapshot.MOBILERUN_CLOUD_API_TIMEOUT == 23.5
    assert snapshot.MOBILERUN_DEVICE_AUTH_REQUEST_TIMEOUT == 17
    assert snapshot.MOBILERUN_DEVICE_AUTH_MIN_POLL_INTERVAL == 2
    assert snapshot.MOBILERUN_DEVICE_AUTH_SLOW_DOWN_BUMP == 3
    assert (
        snapshot.mobilerun_cloud_credential_path
        == tmp_path / "credentials" / "mobilerun-cloud.json"
    )
    assert "app_name" not in settings.Settings.model_fields


def test_cloud_credential_path_reads_settings_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    path = settings.get_settings().mobilerun_cloud_credential_path
    assert path == tmp_path / "credentials" / "mobilerun-cloud.json"
    assert isinstance(path, Path)


def test_sdk_paths_read_at_call_time(monkeypatch):
    monkeypatch.setenv("ANDROID_HOME", "/custom/sdk")
    assert str(settings.get_settings().ANDROID_HOME) == "/custom/sdk"


def test_configurable_defaults_are_typed_fields_and_read_fresh(monkeypatch):
    defaults = settings.get_settings()
    assert defaults.MOBILERUN_AUTH_URL == "https://cloud.mobilerun.ai/api/auth"
    assert defaults.MOBILERUN_CLOUD_BASE_URL == "https://api.mobilerun.ai/v1"
    monkeypatch.setenv("MOBILERUN_AUTH_URL", "https://auth.example")
    monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", "https://cloud.example")
    monkeypatch.setenv(
        "MOBILERUN_AGENTS", '{"custom":{"skills":["global","project"],"mcp":null}}'
    )
    current = settings.get_settings()
    assert current.MOBILERUN_AUTH_URL == "https://auth.example"
    assert current.MOBILERUN_CLOUD_BASE_URL == "https://cloud.example"
    assert current.MOBILERUN_AGENTS["custom"].skills == ("global", "project")


def test_cloud_environment_is_read_fresh(monkeypatch, tmp_path):
    store = LoginStore(tmp_path / "login.json")
    store.save({"api_key": "saved-placeholder"})
    monkeypatch.setenv("MOBILERUN_API_KEY", "secret-placeholder-one")
    monkeypatch.setenv("MOBILERUN_DEVICE_TOKEN", "two")
    current = settings.get_settings()
    assert current.MOBILERUN_API_KEY == SecretStr("secret-placeholder-one")
    assert "secret-placeholder-one" not in repr(current)
    assert store.resolve_api_key() == SecretStr("secret-placeholder-one")
    monkeypatch.setenv("MOBILERUN_API_KEY", "secret-placeholder-changed")
    assert store.resolve_api_key() == SecretStr("secret-placeholder-changed")
    monkeypatch.delenv("MOBILERUN_API_KEY")
    assert store.resolve_api_key() == SecretStr("saved-placeholder")
    monkeypatch.setenv("MOBILERUN_API_KEY", "")
    assert store.resolve_api_key() == SecretStr("saved-placeholder")


def test_saved_portal_token_is_platform_scoped_until_environment_override(monkeypatch):
    device = MobileConfig.from_dict(
        {"device": {"platform": "ios", "auth_token": "saved-placeholder"}}
    ).device

    monkeypatch.delenv("MOBILERUN_DEVICE_TOKEN", raising=False)
    assert device.resolve_auth_token("android") is None
    assert device.resolve_auth_token("ios") == "saved-placeholder"

    monkeypatch.setenv("MOBILERUN_DEVICE_TOKEN", "override-placeholder")
    assert device.resolve_auth_token("android") == "override-placeholder"
    assert device.resolve_auth_token("ios") == "override-placeholder"


def test_do_not_track_is_read_from_unprefixed_environment(monkeypatch):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert get_settings().DO_NOT_TRACK is True
    monkeypatch.setenv("DO_NOT_TRACK", "0")
    assert get_settings().DO_NOT_TRACK is False


@pytest.mark.parametrize("value", ["", " false ", "OFF", "no", "n", "f"])
def test_do_not_track_false_values_remain_supported(monkeypatch, value):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("DO_NOT_TRACK", value)
    assert get_settings().DO_NOT_TRACK is False


def test_do_not_track_unknown_value_disables_tracking(monkeypatch):
    from mobilerun.config.settings import get_settings

    monkeypatch.setenv("DO_NOT_TRACK", "anything")
    assert get_settings().DO_NOT_TRACK is True


@pytest.mark.parametrize("value", ["typo", "nan", "inf", "-1"])
def test_invalid_telemetry_timings_use_defaults(monkeypatch, value):
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    monkeypatch.setenv("MOBILERUN_TELEMETRY_EXIT_TIMEOUT", value)
    monkeypatch.setenv("MOBILERUN_TELEMETRY_REQUEST_TIMEOUT", value)
    monkeypatch.setenv("MOBILERUN_TELEMETRY_FLUSH_INTERVAL", value)

    current = settings.get_settings()
    assert current.MOBILERUN_TELEMETRY_EXIT_TIMEOUT == 2.0
    assert current.MOBILERUN_TELEMETRY_REQUEST_TIMEOUT == 2.0
    assert current.MOBILERUN_TELEMETRY_FLUSH_INTERVAL == 0.5


def test_valid_telemetry_timings_override_defaults(monkeypatch):
    monkeypatch.setenv("MOBILERUN_TELEMETRY_EXIT_TIMEOUT", "0")
    monkeypatch.setenv("MOBILERUN_TELEMETRY_REQUEST_TIMEOUT", "1.5")
    monkeypatch.setenv("MOBILERUN_TELEMETRY_FLUSH_INTERVAL", "0.25")

    current = settings.get_settings()
    assert current.MOBILERUN_TELEMETRY_EXIT_TIMEOUT == 0.0
    assert current.MOBILERUN_TELEMETRY_REQUEST_TIMEOUT == 1.5
    assert current.MOBILERUN_TELEMETRY_FLUSH_INTERVAL == 0.25
