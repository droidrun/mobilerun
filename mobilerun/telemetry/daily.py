"""Daily claim for successful CLI device commands."""

from datetime import UTC, date, datetime

from filelock import FileLock

from mobilerun.config.settings import get_settings
from mobilerun.telemetry.tracker import tracking_enabled


def claim_device_day() -> bool:
    """Reserve today's attempt for this installation without waiting for a lock."""
    if not tracking_enabled():
        return False
    path = get_settings().MOBILERUN_USER_CONFIG_DIR / "cli_device_connected.day"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=0):
        today = datetime.now(UTC).date()
        try:
            if date.fromisoformat(path.read_text()) == today:
                return False
        except (FileNotFoundError, ValueError):
            pass
        path.write_text(today.isoformat())
        return True
