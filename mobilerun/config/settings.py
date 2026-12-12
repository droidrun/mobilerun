"""Shared protocol constants, runtime tunables and credential paths."""

from math import isfinite
from pathlib import Path
from typing import Literal

import platformdirs
from pydantic import BaseModel, Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_APP_NAME = "droidrun"  # Preserve the existing user configuration directory.


class AgentPaths(BaseModel):
    """User and project paths for each agent integration."""

    skills: tuple[str, str | None] | None
    mcp: tuple[str, str | None] | None
    # Kept as untyped feature data so shared settings never import MCP.
    mcp_format: dict[str, object] | None = None


class Settings(BaseSettings):
    """Shared runtime settings, read from the environment on every get_settings() call."""

    @staticmethod
    def _default_config_dir() -> Path:
        return Path(platformdirs.user_config_dir(_APP_NAME))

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

    MOBILERUN_USER_CONFIG_DIR: Path = Field(default_factory=_default_config_dir)
    """User configuration directory."""

    MOBILERUN_CONFIG: str | None = None
    """User configuration file override."""

    MOBILERUN_CREDENTIALS_FILE: Path | None = None
    """Local credentials YAML (package → name → fields). Defaults to <MOBILERUN_USER_CONFIG_DIR>/credentials.yaml."""

    MOBILERUN_LOG_LEVEL: Literal["quiet", "normal", "verbose", "debug"] | None = None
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

    # ── Remote agent

    MOBILERUN_REMOTE_AGENT_RUN_TIMEOUT_SECONDS: float = Field(300.0, gt=0, allow_inf_nan=False)  # fmt: skip
    """Maximum seconds for a remote agent decision loop by default."""

    MOBILERUN_REMOTE_AGENT_REQUEST_TIMEOUT_SECONDS: float = Field(30.0, gt=0, allow_inf_nan=False)  # fmt: skip
    """Maximum wall-clock seconds for one remote agent request by default."""

    MOBILERUN_REMOTE_AGENT_MAX_RESPONSE_BYTES: int = Field(1048576, gt=0)
    """Maximum bytes in a remote agent response."""

    # ── Run recording

    MOBILERUN_RUNS_DIR: Path | None = None
    """Run directory override. Defaults to <MOBILERUN_USER_CONFIG_DIR>/runs."""

    MOBILERUN_RUN_SETTLE_SECONDS: float = Field(0.25, ge=0, allow_inf_nan=False)
    """Seconds to wait between a recorded action and its after-screen sample."""

    # ── Cloud API and tasks

    MOBILERUN_API_KEY: SecretStr | None = None
    """Cloud API key, taking precedence over the saved login."""

    MOBILERUN_CLOUD_PROXY_COUNTRY: str = Field("us", min_length=1)
    """Cloud proxy country."""
    MOBILERUN_CLOUD_PROXY_SMART_IP: bool = True
    """Cloud proxy smart ip."""

    MOBILERUN_CLOUD_BASE_URL: str = "https://api.mobilerun.ai/v1"
    """Cloud base url."""

    MOBILERUN_CLOUD_API_TIMEOUT: float = 10.0
    """Cloud api timeout."""

    MOBILERUN_CLOUD_NUMBER_CAPACITY_CONCURRENCY: int = Field(10, ge=1)
    """Maximum concurrent country capacity lookups for the CLI."""

    MOBILERUN_CLOUD_NUMBER_READY_TIMEOUT_SECONDS: float = Field(600.0, gt=0)
    """Max seconds to wait for a new cloud number to become active."""

    MOBILERUN_CLOUD_TASK_TIMEOUT_SECONDS: float = 1800.0
    """Cloud task timeout seconds."""

    MOBILERUN_CLOUD_TASK_STOP_TIMEOUT_SECONDS: float = Field(5.0, gt=0, allow_inf_nan=False)  # fmt: skip
    """Maximum time for a best-effort cloud task stop during cleanup."""

    MOBILERUN_CLOUD_TASK_RESPONSE_MARGIN_SECONDS: float = Field(60.0, ge=0, allow_inf_nan=False)  # fmt: skip
    """Extra local wait after the server timeout for the response and final status."""

    MOBILERUN_CLOUD_TASK_POLL_INTERVAL_SECONDS: float = 2.0
    """Cloud task poll interval seconds."""

    MOBILERUN_WEBHOOK_PAGE_SIZE: int = Field(100, ge=1, le=100)
    """Number of webhook endpoints requested per page."""

    MOBILERUN_WEBHOOK_PING_TIMEOUT: float = Field(15.0, gt=0, le=60)
    """Max seconds to wait for a signed webhook test delivery."""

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

    @field_validator("MOBILERUN_CREDENTIALS_FILE", "MOBILERUN_RUNS_DIR", mode="before")
    @classmethod
    def _empty_path_uses_default(cls, value):
        return None if value == "" else value

    @property
    def runs_dir(self) -> Path:
        """Resolve the recording directory without creating it."""
        return (
            self.MOBILERUN_RUNS_DIR or self.MOBILERUN_USER_CONFIG_DIR / "runs"
        ).expanduser()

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
