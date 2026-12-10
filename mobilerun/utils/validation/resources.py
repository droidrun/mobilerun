"""Shared validation of resource inputs."""

from mobilerun.errors.base import InvalidParameter


def validate_id(value: object, parameter: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise InvalidParameter(parameter, "use a non-empty string")


def validate_timeout(value: object, parameter: str = "payment_timeout") -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value < float("inf")
    ):
        raise InvalidParameter(parameter, "use a positive finite number")
