"""CLI help remains usable without client-side billing controls."""

import subprocess
import sys

import pytest

from mobilerun.cli.base.errors import safe_error_message
from mobilerun.errors.base import InvalidParameter


def test_invalid_parameter_message_is_visible() -> None:
    error = InvalidParameter("country", "a two-letter code")
    assert safe_error_message(error) == "Invalid country: a two-letter code."


@pytest.mark.parametrize("group", ["number", "mailbox", "proxy", "device", "account"])
def test_group_help_loads_without_billing(group: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "mobilerun", group, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--billing" not in result.stdout
