"""Shared validation of resource inputs."""

from mobilerun.errors.base import InvalidParameter


def validate_id(value: object, parameter: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise InvalidParameter(parameter, "use a non-empty string")


def validate_literal(
    value: object, parameter: str, choices: tuple[object, ...]
) -> None:
    if not isinstance(value, str) or value not in choices:
        raise InvalidParameter(parameter, "use a supported value")


def validate_positive_int(value: object, parameter: str) -> None:
    if type(value) is not int or value < 1:
        raise InvalidParameter(parameter, "use a positive integer")


def validate_timeout(value: object, parameter: str = "payment_timeout") -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value < float("inf")
    ):
        raise InvalidParameter(parameter, "use a positive finite number")
