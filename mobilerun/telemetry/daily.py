"""Daily claim for successful CLI device connections."""

from datetime import UTC, date, datetime

from filelock import FileLock

from mobilerun.config.settings import get_settings
from mobilerun.telemetry.tracker import _default


def claim_device_day() -> bool:
    """Reserve today's attempt for this installation without waiting for a lock."""
    if _default._disabled():
        _default._discard()
        return False
    path = get_settings().MOBILERUN_USER_CONFIG_DIR / "cli_device_connected.day"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=0):
        today = datetime.now(UTC).date()
        try:
            if date.fromisoformat(path.read_text()) >= today:
                return False
        except FileNotFoundError:
            pass
        path.write_text(today.isoformat())
        return True
