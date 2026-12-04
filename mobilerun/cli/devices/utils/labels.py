"""Device labels safe for terminal output."""

from urllib.parse import urlsplit


def display_label(identifier: str | None) -> str:
    """Show a URL's origin without credentials, path, query, or fragment."""
    if identifier is None:
        return "unknown device"
    if "://" not in identifier and not identifier.startswith("//"):
        return identifier
    try:
        parts = urlsplit(identifier)
    except ValueError:
        return "remote device"
    host = parts.netloc.rsplit("@", 1)[-1]
    return (
        f"{parts.scheme + ':' if parts.scheme else ''}//{host}"
        if host
        else "remote device"
    )
