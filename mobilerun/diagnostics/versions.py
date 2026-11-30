from typing import TypeAlias

import requests

VersionTuple: TypeAlias = tuple[int, ...]


def parse_version_tuple(version_str: str) -> VersionTuple:
    """Parse a version string like '0.4.23' or 'v0.4.23' into a comparable tuple."""
    cleaned = version_str.lstrip("v").strip()
    parts = []
    for p in cleaned.split("."):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def get_latest_sdk_version() -> str | None:
    """Return the latest framework GitHub release tag, if available."""
    try:
        response = requests.get(
            "https://api.github.com/repos/droidrun/mobilerun/releases/latest",
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        tag = data.get("tag_name") if isinstance(data, dict) else None
        return tag.removeprefix("v") if isinstance(tag, str) and tag else None
    except (requests.RequestException, ValueError):
        return None
