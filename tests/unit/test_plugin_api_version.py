"""The add-on contract uses an integer version marker."""

from mobilerun.version import PLUGIN_API_VERSION


def test_plugin_api_version():
    assert type(PLUGIN_API_VERSION) is int
    assert PLUGIN_API_VERSION == 1
