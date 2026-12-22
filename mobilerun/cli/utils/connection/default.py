"""Read and update the saved default without discarding other config keys."""

import os

from mobilerun.config.loader import ConfigLoader
from mobilerun.config.user_config import DeviceConfig


def device_target(
    explicit: str | None, config: DeviceConfig, kind: str | None = None
) -> tuple[str | None, str | None]:
    """Resolve a target before interactive discovery, retaining an Android env hint."""
    if explicit:
        return explicit, kind
    if kind in (None, "android") and (
        serial := os.environ.get("ANDROID_SERIAL", "").strip()
    ):
        return serial, "android"
    return config.serial, kind


def save_default_device(serial: str | None, *, config_path: str | None = None) -> None:
    """Persist the selected device without replacing other settings."""
    ConfigLoader.update(
        lambda config: setattr(config.device, "serial", serial), config_path=config_path
    )
