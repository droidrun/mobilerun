"""Report successful device commands without affecting their outcome."""

from typing import get_args

from mobilerun_core import BackendKind, Device

from mobilerun.telemetry import capture
from mobilerun.telemetry.daily import claim_device_day


def report_device_command(device: Device) -> None:
    """Capture the device metadata available after the command succeeded."""
    try:
        if claim_device_day():
            info = device.info()
            platform = info.platform.lower()
            capture(
                "cli_device_connected",
                {
                    "platform": (
                        platform if platform in ("android", "ios") else "unknown"
                    ),
                    "backend": (
                        info.backend if info.backend in get_args(BackendKind) else None
                    ),
                },
            )
    except Exception:
        pass
