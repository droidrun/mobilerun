from mobilerun.models.diagnostics import VersionTuple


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
