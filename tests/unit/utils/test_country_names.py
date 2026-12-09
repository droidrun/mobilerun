"""Country names used by account resource displays."""

from mobilerun.utils.countries import country_name
from mobilerun.utils.countries.names import COUNTRY_NAMES


def test_iso_country_names_and_fallback():
    assert country_name("nl") == "Netherlands"
    assert country_name("DE") == "Germany"
    assert country_name("zz") == "ZZ"
    assert len(COUNTRY_NAMES) == 249
