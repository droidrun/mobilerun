"""Checks for values shared by declarations and deployment."""

from uuid import UUID

from ..errors import SandboxDeclarationError

WEBHOOK_REGISTER_HINT = "mobilerun webhook register <url>"
_UNSAFE_FIELD_PARTS = {"__proto__", "prototype", "constructor"}


def is_result_path_part(part: str) -> bool:
    """Check a literal key in the worker's dot-separated template syntax."""
    return (
        bool(part)
        and part == part.strip().strip("\ufeff").strip()
        and not any(char in part for char in ".{}")
        and part.lower() not in _UNSAFE_FIELD_PARTS
    )


def webhook_endpoint_id(value: str) -> str:
    """Return a canonical endpoint ID without exposing invalid input."""
    if isinstance(value, str):
        try:
            return str(UUID(value))
        except ValueError:
            pass
    raise SandboxDeclarationError(
        f"webhook= takes a webhook endpoint ID. Register one first: {WEBHOOK_REGISTER_HINT}"
    )


def validate_device(device: str | None) -> None:
    if device is not None and (not isinstance(device, str) or not device.strip()):
        raise SandboxDeclarationError("Device must be a nonempty string")
