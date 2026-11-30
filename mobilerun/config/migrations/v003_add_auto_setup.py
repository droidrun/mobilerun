"""Migration v3: Add device.auto_setup field."""

from typing import Any, Dict

VERSION = 3


def migrate(config: Dict[str, Any]) -> Dict[str, Any]:
    """Add auto_setup to device config (defaults to True)."""
    # Do not mutate aliases to the original device mapping elsewhere in the file.
    device = config.get("device", {}).copy()
    device.setdefault("auto_setup", True)
    config["device"] = device
    return config
