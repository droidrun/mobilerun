"""Client input diagnostics work with generic framework and Python handlers."""

from mobilerun import errors


def test_invalid_parameter_is_a_framework_value_error():
    kind = getattr(errors, "InvalidParameter", None)
    assert kind is not None, "Missing shared client input error"
    error = kind("country", "use a two-letter country code")
    assert isinstance(error, errors.MobilerunError)
    assert isinstance(error, ValueError)
    assert str(error) == "Invalid country: use a two-letter country code."
