"""The shared Mobilerun config.yaml file."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from mobilerun.errors.config import OutdatedConfigError as _OutdatedConfigError

from .file import ConfigFile as _ConfigFile
from .migrations import CURRENT_VERSION, migrate
from .user_config import MobileConfig


class ConfigLoader(_ConfigFile[MobileConfig]):
    """The shared config.yaml file and its Mobilerun migrations."""

    APP_NAME = "droidrun"
    CONFIG_FILE = "config.yaml"
    config_type = MobileConfig
    WRITE_DEFAULTS = True
    USE_ENV_PATH = True
    CONFIG_VERSION = CURRENT_VERSION
    _invalid_config_error = _OutdatedConfigError

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MobileConfig:
        return cls.config_type.from_dict(data)

    @classmethod
    def to_dict(cls, config: MobileConfig) -> dict[str, Any]:
        return config.to_dict()

    @classmethod
    def parse_yaml(cls, text: str) -> object:
        # Unlike new config files, config.yaml rejects an empty document.
        return yaml.safe_load(text)

    @classmethod
    def migrate_dict(cls, data: dict[str, Any]) -> dict[str, Any]:
        return migrate(data)

    @classmethod
    def save(cls, config: MobileConfig) -> Path:
        """Save config.yaml, retaining unmodeled keys already on disk."""
        path = cls.get_user_config_path()
        data = cls.to_dict(config)
        if path.exists():
            existing = cls.parse_yaml(path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                raise _OutdatedConfigError(
                    f"Invalid config at {path}: config must be a mapping"
                )
            logging = existing.get("logging")
            data = {
                **data,
                **existing,
                "device": data["device"],
                "logging": {
                    **data["logging"],
                    **(logging if isinstance(logging, dict) else {}),
                    **asdict(config.logging),
                },
                "credentials": data["credentials"],
            }
        data["_version"] = cls.CONFIG_VERSION
        return cls._save_dict(data, path)
