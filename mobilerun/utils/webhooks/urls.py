"""Validate and canonicalize HTTPS webhook destinations without exposing them."""

from pydantic import HttpUrl

from mobilerun.errors.cloud import CloudValidationError

_WEBHOOK_URL_MAX_LENGTH = 2048


def _validate_webhook_url_length(value: str) -> None:
    if len(value) > _WEBHOOK_URL_MAX_LENGTH:
        raise CloudValidationError(
            f"Webhook URL exceeds {_WEBHOOK_URL_MAX_LENGTH} characters."
        )


def validate_webhook_url(value: str) -> str:
    """Return the canonical HTTPS registration URL or raise a value-safe error."""
    if not isinstance(value, str):
        raise CloudValidationError("Webhook URL must be a string.")
    _validate_webhook_url_length(value)
    if any(
        c.isspace() or ord(c) < 32 or 127 <= ord(c) <= 159 or c == "\\" for c in value
    ):
        raise CloudValidationError(
            "Remove whitespace, control characters and backslashes from the URL."
        )
    if not value.lower().startswith("https://"):
        raise CloudValidationError("Webhook URL must start with https://.")
    parsed = None
    if value[8:9] not in ("", "/", "?", "#"):
        try:
            parsed = HttpUrl(value)
        except ValueError:
            pass  # Do not chain the parser error: it contains the caller's URL.
    if parsed is None:
        raise CloudValidationError(
            "Webhook URL needs a valid hostname and port (if specified)."
        )
    if parsed.username is not None or parsed.password is not None:
        raise CloudValidationError(
            "Remove the username or password from the webhook URL."
        )
    if parsed.fragment is not None:
        raise CloudValidationError("Remove the fragment (#…) from the webhook URL.")
    # webhooks-api's normalizeUrl removes trailing slashes only from the path.
    base, separator, query = str(parsed).partition("?")
    if parsed.path and parsed.path != "/":
        base = base.rstrip("/")
        if not parsed.path.rstrip("/"):
            base += "/"
    canonical = base + separator + query
    _validate_webhook_url_length(canonical)
    return canonical
