"""Framework and core share cloud settings and login storage."""

from mobilerun_core.config.settings import Settings as CoreSettings
from mobilerun_core.config.settings import get_settings as get_core_settings

from mobilerun.clients.local.login_store import LoginStore
from mobilerun.config.settings import Settings, get_settings


def test_framework_does_not_override_core_owned_settings():
    names = {
        "MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS",
        "MOBILERUN_WEBHOOK_PAGE_SIZE",
        "MOBILERUN_WEBHOOK_PING_TIMEOUT",
    }
    assert names.isdisjoint(Settings.__annotations__)


def test_framework_inherits_core_settings_and_shares_login(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_USER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_CLOUD_BASE_URL", "https://cloud.example/v1")
    for name in (
        "MOBILERUN_API_KEY",
        "MOBILERUN_CLOUD_API_KEY",
        "MOBILERUN_BASE_URL",
        "MOBILERUN_API_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    get_core_settings.cache_clear()
    if hasattr(get_settings, "cache_clear"):
        get_settings.cache_clear()
    try:
        assert issubclass(Settings, CoreSettings)
        framework = get_settings()
        core = get_core_settings()
        assert framework.MOBILERUN_CLOUD_BASE_URL == core.MOBILERUN_CLOUD_BASE_URL
        store = LoginStore.from_settings()
        store.save({"api_key": "fixture-key"})
        assert (
            store.path
            == core.MOBILERUN_USER_CONFIG_DIR / "credentials" / "mobilerun-cloud.json"
        )
        assert store.path.is_file()
    finally:
        get_core_settings.cache_clear()
        if hasattr(get_settings, "cache_clear"):
            get_settings.cache_clear()
