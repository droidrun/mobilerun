import pytest

from mobilerun.errors.base import InvalidParameter
from mobilerun.utils.webhooks.urls import validate_webhook_url


@pytest.mark.parametrize("url", ["ftp://example.com", "http://", "https://bad host"])
def test_invalid_url_error_omits_url(url):
    with pytest.raises(InvalidParameter) as error:
        validate_webhook_url(url)
    assert url not in str(error.value)


def test_http_url_is_accepted():
    assert validate_webhook_url("http://example.com/hook") == "http://example.com/hook"
