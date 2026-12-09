"""Local ADB discovery guidance."""

import os
import shutil
from pathlib import Path


def adb_missing(error: BaseException | None = None) -> bool:
    """Identify a missing executable, optionally from core's discovery error."""
    if error is not None:
        return isinstance(error, RuntimeError) and str(error) == "adb not on PATH"
    return shutil.which("adb") is None


def adb_missing_message() -> str:
    """Explain how to make platform-tools available."""
    message = (
        "Local inventory unavailable: `adb` not found on PATH. Install Android "
        "platform-tools or add it to PATH, e.g. export "
        'PATH="$HOME/Library/Android/sdk/platform-tools:$PATH".'
    )
    roots = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT")]
    roots.append(str(Path.home() / "Library/Android/sdk"))
    for root in roots:
        if (
            root
            and (path := Path(root).expanduser() / "platform-tools" / "adb").is_file()
        ):
            return f"{message} Found adb at {path}."
    return message
