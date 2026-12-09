"""Country display name lookup."""

from mobilerun.utils.countries.names import COUNTRY_NAMES


def country_name(code: str) -> str:
    """Return the English country name, or the uppercase unknown code."""
    code = code.upper()
    return COUNTRY_NAMES.get(code, code)
