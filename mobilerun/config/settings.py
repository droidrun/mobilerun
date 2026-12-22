"""Shared protocol constants, runtime tunables and credential paths."""

import logging
import re
from math import isfinite
from pathlib import Path
from typing import get_args

import platformdirs
from mobilerun_core.config.settings import Settings as CoreSettings
from mobilerun_core.models.proxy import ProxyProductType
from pydantic import BaseModel, Field, ValidationInfo, field_validator
from pydantic_settings import SettingsConfigDict

from mobilerun.models.checkout import RentalPlan
from mobilerun.models.credentials import FieldType
from mobilerun.models.logging import LogLevel

_APP_NAME = "droidrun"  # Preserve the existing user configuration directory.
ADB_ADDRESS_PATTERN = r"(?:[A-Za-z0-9][A-Za-z0-9.-]*|\[[0-9A-Fa-f:]+\])"
ADB_PORT_PATTERN = r":[0-9]{1,5}"
ANDROID_BACKENDS = frozenset({"local-android-adb", "local-android-http"})

# CLI defaults and add-on contract.
SHELLS = ("zsh", "bash", "fish")
BUTTONS = ("back", "home", "enter")
MEDIA_DIR = "/sdcard/DCIM/Camera"
DOWNLOAD_DIR = "/sdcard/Download"
PLUGIN_API_VERSION = 1
KIND_FLAGS = ("android", "ios", "cloud", "remote")
DEFAULT_DEVICE_CLIENT_ID = "mobilerun-cli"
PROXY_TYPES = get_args(ProxyProductType)
FIELD_ORDER = get_args(FieldType)
FIELD_TYPES = frozenset(FIELD_ORDER)

# Cloud billing and transport.
RENTAL_PLANS = get_args(RentalPlan)
AWAITING_PAYMENT = "awaiting_payment"
AWAITING_PAYMENT_STATUSES = frozenset({AWAITING_PAYMENT, "pending_payment"})
TIMEOUT_MESSAGE = "Timed out waiting for {resource} {resource_id}; check the dashboard."
RETRY_AFTER = re.compile(
    r"[0-9]{1,10}|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), [0-9]{2} "
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
    r"[0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2} GMT"
)

# CLI status presentation.
STATUS_STYLES = {
    **dict.fromkeys(
        ("active", "ready", "running", "connected", "completed"), ("●", "green")
    ),
    **dict.fromkeys(
        (
            "pending",
            AWAITING_PAYMENT,
            "provisioning",
            "starting",
            "prepared",
            "queued",
            "created",
            "cancelling",
        ),
        ("●", "yellow"),
    ),
    **dict.fromkeys(
        ("inactive", "stopped", "released", "expired", "cancelled"), ("○", "dim")
    ),
    **dict.fromkeys(("error", "failed"), ("●", "red")),
}

# iOS screen presentation.
IOS_LAYOUT = {
    "Window",
    "Window (Main)",
    "ScrollView",
    "CollectionView",
    "Table",
    "Toolbar",
    "TabBar",
    "StatusBar",
    "PageIndicator",
}
IOS_ACTIONABLE = {
    "Icon",
    "Button",
    "SearchField",
    "TextField",
    "SecureTextField",
    "TextView",
    "Cell",
    "StaticText",
    "Image",
    "Switch",
}
IOS_SPRINGBOARD = "com.apple.springboard"
IOS_CLOCK = re.compile(r"\d{1,2}:\d{2}")

# Logging presentation and verbosity.
COLORS = frozenset(
    {"blue", "cyan", "green", "red", "yellow", "magenta", "white", "dim"}
)
VERBOSE = 15
LOG_LEVELS: dict[LogLevel, int] = {
    "quiet": logging.WARNING,
    "normal": logging.INFO,
    "verbose": VERBOSE,
    "debug": logging.DEBUG,
}


class AgentPaths(BaseModel):
    """User and project paths for each agent integration."""

    skills: tuple[str, str | None] | None
    mcp: tuple[str, str | None] | None
    # Kept as untyped feature data so shared settings never import MCP.
    mcp_format: dict[str, object] | None = None


class Settings(CoreSettings):
    """Shared runtime settings, read from the environment on every get_settings() call."""

    @staticmethod
    def _default_smoke_apk() -> str:
        return str(
            Path(platformdirs.user_cache_dir(_APP_NAME)) / "smoke" / "counter.apk"
        )

    @staticmethod
    def _default_agents() -> dict[str, AgentPaths]:
        return {
            "claude-code": AgentPaths(
                skills=(".claude/skills", ".claude/skills"),
                mcp=(".claude.json", ".mcp.json"),
            ),
            "codex": AgentPaths(
                skills=(".agents/skills", ".agents/skills"),
                mcp=(".codex/config.toml", ".codex/config.toml"),
            ),
            "opencode": AgentPaths(
                skills=(".config/opencode/skills", ".opencode/skills"),
                mcp=(".config/opencode/opencode.json", "opencode.json"),
            ),
            "cursor": AgentPaths(
                skills=(".cursor/skills", ".cursor/skills"),
                mcp=(".cursor/mcp.json", ".cursor/mcp.json"),
            ),
        }

    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore",
        env_file=None,
        secrets_dir=None,
        hide_input_in_errors=True,
        use_attribute_docstrings=True,
    )

    # ── Paths / user config

    MOBILERUN_CONFIG: str | None = None
    """User configuration file override."""

    MOBILERUN_CREDENTIALS_FILE: Path | None = None
    """Local credentials YAML (package → name → fields). Defaults to <MOBILERUN_USER_CONFIG_DIR>/credentials.yaml."""

    MOBILERUN_LOG_LEVEL: LogLevel | None = None
    """Log level."""

    DO_NOT_TRACK: bool = False
    """Disable anonymous telemetry."""

    MOBILERUN_POSTHOG_HOST: str = "https://eu.i.posthog.com"
    """PostHog telemetry ingestion host."""
    MOBILERUN_POSTHOG_PROJECT_API_KEY: str = "phc_XyD3HKIsetZeRkmnfaBughs8fXWYArSUFc30C0HmRiO"  # fmt: skip
    """Public PostHog project API key."""
    MOBILERUN_TELEMETRY_EXIT_TIMEOUT: float = 2.0
    """Maximum seconds to flush telemetry at process exit."""
    MOBILERUN_TELEMETRY_REQUEST_TIMEOUT: float = 2.0
    """Telemetry upload request timeout in seconds."""
    MOBILERUN_TELEMETRY_FLUSH_INTERVAL: float = 0.5
    """Telemetry upload interval in seconds."""

    MOBILERUN_AGENTS: dict[str, AgentPaths] = Field(default_factory=_default_agents)
    """Skill and MCP configuration paths by agent."""

    ANDROID_HOME: str | None = None
    """Android SDK location."""
    ANDROID_SDK_ROOT: str | None = None
    """Android SDK root directory."""
    MOBILERUN_SMOKE_APK: str = Field(default_factory=_default_smoke_apk)
    """Demo APK to install. Defaults to smoke/counter.apk in the user cache."""

    # ── Devices

    MOBILERUN_ANDROID_DEVICE_TYPE: str | None = None
    """Android device type."""

    # ── Cloud API

    MOBILERUN_CLOUD_PROXY_COUNTRY: str = Field("us", min_length=1)
    """Cloud proxy country."""
    MOBILERUN_CLOUD_PROXY_SMART_IP: bool = True
    """Cloud proxy smart ip."""

    MOBILERUN_CLOUD_API_TIMEOUT: float = 10.0
    """Cloud api timeout."""

    MOBILERUN_CLOUD_NUMBER_CAPACITY_CONCURRENCY: int = Field(10, ge=1)
    """Maximum concurrent country capacity lookups for the CLI."""

    # ── Device authentication

    MOBILERUN_AUTH_URL: str = "https://cloud.mobilerun.ai/api/auth"
    """Auth url."""

    MOBILERUN_DEVICE_AUTH_REQUEST_TIMEOUT: float = 10.0
    """Device auth request timeout."""

    MOBILERUN_DEVICE_AUTH_MIN_POLL_INTERVAL: float = 5.0
    """Device auth min poll interval."""

    MOBILERUN_DEVICE_AUTH_SLOW_DOWN_BUMP: float = 5.0
    """Device auth slow down bump."""

    # ── Model screenshots

    MOBILERUN_MODEL_SCREENSHOT_MAX_SIDE: int = 2048
    """Model screenshot max side."""

    MOBILERUN_SCREEN_CONCISE_MIN_ELEMENT_SIZE: int = 5
    """Minimum width and height for elements included in concise screen output."""

    MOBILERUN_SCREEN_DETAILED_MIN_VISIBILITY: float = 0.1
    """Minimum visible fraction for elements included in detailed screen output."""

    @field_validator("DO_NOT_TRACK", mode="before")
    @classmethod
    def parse_do_not_track(cls, value: str | bool) -> bool:
        """Parse the opt-out flag without loading shared settings."""
        if isinstance(value, str):
            return value.strip().lower() not in (
                "",
                "0",
                "false",
                "off",
                "no",
                "n",
                "f",
            )
        return value

    @field_validator(
        "MOBILERUN_TELEMETRY_EXIT_TIMEOUT",
        "MOBILERUN_TELEMETRY_REQUEST_TIMEOUT",
        "MOBILERUN_TELEMETRY_FLUSH_INTERVAL",
        mode="before",
    )
    @classmethod
    def _telemetry_timing_or_default(
        cls, value: str | float, info: ValidationInfo
    ) -> float:
        name = info.field_name
        assert name is not None
        default = cls.model_fields[name].default
        try:
            seconds = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        if isfinite(seconds) and (
            seconds > 0 or (seconds == 0 and name == "MOBILERUN_TELEMETRY_EXIT_TIMEOUT")
        ):
            return seconds
        return default

    @field_validator("MOBILERUN_AUTH_URL", "MOBILERUN_CLOUD_BASE_URL", mode="before")
    @classmethod
    def _empty_url_uses_default(cls, value: str, info):
        if value == "":
            return cls.model_fields[info.field_name].default
        return value

    @field_validator("MOBILERUN_CREDENTIALS_FILE", mode="before")
    @classmethod
    def _empty_path_uses_default(cls, value):
        return None if value == "" else value

    @property
    def local_credentials_path(self) -> Path:
        return (
            self.MOBILERUN_CREDENTIALS_FILE
            or self.MOBILERUN_USER_CONFIG_DIR / "credentials.yaml"
        ).expanduser()

    @property
    def mobilerun_cloud_credential_path(self) -> Path:
        return self.MOBILERUN_USER_CONFIG_DIR / "credentials" / "mobilerun-cloud.json"


def get_settings() -> Settings:
    return Settings()
