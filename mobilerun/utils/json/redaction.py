"""Redacted JSON projection for recording artifacts."""

from math import isfinite

from pydantic import JsonValue

from mobilerun.utils.redaction import Redactor, redact


def safe_json(value: object, redactor: Redactor) -> JsonValue:
    """Project JSON values without exposing opaque objects or sensitive keys."""
    if isinstance(value, dict):
        return {
            redact(redactor.redact(key)): safe_json(item, redactor)
            for key, item in value.items()
            if isinstance(key, str)
        }
    if isinstance(value, (list, tuple)):
        return [safe_json(item, redactor) for item in value]
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not isfinite(value):
            return "***"
        if redact(str(value)) != str(value):
            return "***"
        return redactor.redact_json(value, whole_value=True)
    return "***"
