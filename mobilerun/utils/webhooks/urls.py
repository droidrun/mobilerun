"""Validate and canonicalize webhook destinations without exposing them."""

from pydantic import HttpUrl

from mobilerun.errors.base import InvalidParameter

_WEBHOOK_URL_MAX_LENGTH = 2048


def _validate_webhook_url_length(value: str) -> None:
    if len(value) > _WEBHOOK_URL_MAX_LENGTH:
        raise InvalidParameter(
            "url", f"use at most {_WEBHOOK_URL_MAX_LENGTH} characters"
        )


def validate_webhook_url(value: str) -> str:
    """Return the canonical HTTP(S) URL or raise a value-safe error."""
    if not isinstance(value, str):
        raise InvalidParameter("url", "use a string")
    _validate_webhook_url_length(value)
    if any(
        c.isspace() or ord(c) < 32 or 127 <= ord(c) <= 159 or c == "\\" for c in value
    ):
        raise InvalidParameter(
            "url", "remove whitespace, control characters and backslashes"
        )
    if not value.lower().startswith(("https://", "http://")):
        raise InvalidParameter("url", "use an http or https URL")
    parsed = None
    authority = value.split("://", 1)[1]
    if authority[:1] not in ("", "/", "?", "#"):
        try:
            parsed = HttpUrl(value)
        except ValueError:
            pass  # Do not chain the parser error: it contains the caller's URL.
    if parsed is None:
        raise InvalidParameter("url", "use a valid hostname and port")
    if parsed.username is not None or parsed.password is not None:
        raise InvalidParameter("url", "remove the username or password")
    if parsed.fragment is not None:
        raise InvalidParameter("url", "remove the fragment")
    # webhooks-api's normalizeUrl removes trailing slashes only from the path.
    base, separator, query = str(parsed).partition("?")
    if parsed.path and parsed.path != "/":
        base = base.rstrip("/")
        if not parsed.path.rstrip("/"):
            base += "/"
    canonical = base + separator + query
    _validate_webhook_url_length(canonical)
    return canonical
