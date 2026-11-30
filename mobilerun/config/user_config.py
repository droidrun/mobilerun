"""Base configuration with opaque pass-through for unmodeled YAML."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from os import PathLike
from typing import Any, Literal, Self

import yaml

from mobilerun.config.env import get_secrets, secret_value
from mobilerun.config.migrations import CURRENT_VERSION, migrate


@dataclass
class DeviceConfig:
    """Saved CLI target and transport preferences for connecting through core.

    ``serial`` is the saved target (serial, cloud ID, or URL). ``device_id``
    is the ID passed when connecting to a visual-remote URL. ``use_tcp``,
    ``portal_mode``, and ``auto_setup`` control Android ADB connections.
    ``platform`` helps classify a saved URL and scopes the stored Portal token;
    ``control_backend="visual-remote"`` selects the visual transport.
    """

    serial: str | None = None
    control_backend: str | None = None
    device_id: str = "auto"
    use_tcp: bool = False
    platform: str = "android"
    portal_mode: Literal["auto", "required", "disabled"] = "auto"
    auto_setup: bool = True
    auth_token: str | None = None

    def resolve_auth_token(self, platform: str | None = None) -> str | None:
        """Use the Portal token override, then the matching platform's saved token."""
        configured = (
            self.auth_token
            if platform is None or platform.lower() == self.platform.lower()
            else None
        )
        return secret_value(get_secrets().MOBILERUN_DEVICE_TOKEN) or configured


@dataclass
class LoggingConfig:
    debug: bool = False
    level: Literal["quiet", "normal", "verbose", "debug"] = "normal"


@dataclass
class MobileConfig:
    """Device, logging and credential settings for the base framework."""

    device: DeviceConfig = field(default_factory=DeviceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    credentials: dict = field(default_factory=dict)
    _unmodeled: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        extras = deepcopy(self._unmodeled)
        return {
            **extras,
            "device": asdict(self.device),
            "logging": {**extras.get("logging", {}), **asdict(self.logging)},
            "credentials": deepcopy(self.credentials),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        data = deepcopy(data)
        if "_version" in data and data["_version"] < CURRENT_VERSION:
            data = migrate(data)
        data.pop("_version", None)
        device = DeviceConfig(**(data.pop("device", None) or {}))
        logging = data.pop("logging", None) or {}
        if not isinstance(logging, dict):
            raise ValueError("logging must be a mapping")
        logging_fields = {entry.name for entry in fields(LoggingConfig)}
        known_logging = {
            key: value for key, value in logging.items() if key in logging_fields
        }
        credentials = data.pop("credentials", None) or {}
        if not isinstance(credentials, dict):
            raise ValueError("credentials must be a mapping")
        config = cls(
            device=device,
            logging=LoggingConfig(**known_logging),
            credentials=credentials,
        )
        unknown_logging = {
            key: value for key, value in logging.items() if key not in logging_fields
        }
        if unknown_logging:
            data["logging"] = unknown_logging
        # A YAML alias can point into a modeled section that callers edit.
        config._unmodeled = deepcopy(data)
        return config

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> Self:
        with open(path, encoding="utf-8") as stream:
            return cls.from_dict(yaml.safe_load(stream) or {})
