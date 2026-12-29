"""Parse explicit local proxy values without disclosing credentials."""

from urllib.parse import unquote, urlsplit

from mobilerun_core import Secret, Socks5Proxy


def socks5_from_url(url: str) -> Socks5Proxy:
    """Parse a SOCKS5 URL, including optional percent-encoded credentials."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
        if (
            parts.scheme == "socks5"
            and host
            and port
            and parts.path in ("", "/")
            and not parts.query
            and not parts.fragment
        ):
            return Socks5Proxy(
                host,
                port,
                user=(
                    Secret(unquote(parts.username))
                    if parts.username is not None
                    else None
                ),
                password=(
                    Secret(unquote(parts.password))
                    if parts.password is not None
                    else None
                ),
            )
    except ValueError:
        pass
    raise ValueError("Invalid SOCKS5 proxy URL")
