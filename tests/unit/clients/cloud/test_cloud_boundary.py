"""Unreadable or corrupt credentials must not look like a logged-out user."""

import pytest

from mobilerun.clients.local.login_store import LoginStore
from mobilerun.errors.credentials import CredentialFormatError, CredentialReadError


@pytest.mark.parametrize("content", ["{broken", "[]", '{"api_key": 123}'])
def test_corrupt_credentials_are_not_silent_logout(tmp_path, content):
    path = tmp_path / "credentials.json"
    path.write_text(content)
    with pytest.raises(CredentialFormatError):
        LoginStore(path).load()


def test_unreadable_credentials_are_not_silent_logout(tmp_path):
    with pytest.raises(CredentialReadError):
        LoginStore(tmp_path).load()


def test_missing_credentials_are_logged_out(tmp_path):
    assert LoginStore(tmp_path / "missing").load() is None
