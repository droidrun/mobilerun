"""Country options are validated before cloud access."""

import pytest
from click.testing import CliRunner

from mobilerun.cli.app import cli


@pytest.mark.parametrize(
    "args",
    [
        ["proxy", "create", "--country", "Deutschland", "--yes"],
        ["number", "create", "--country", "Deutschland", "--yes"],
        ["number", "included", "--country", "Deutschland"],
        [
            "device",
            "cloud",
            "create",
            "--country",
            "Deutschland",
            "--proxy",
            "x",
            "--yes",
        ],
    ],
)
def test_invalid_country_rejected_before_cloud_access(monkeypatch, args):
    def no_network(*args, **kwargs):
        raise AssertionError("cloud access attempted")

    monkeypatch.setattr("mobilerun.cli.proxy.AsyncMobilerun", no_network)
    monkeypatch.setattr("mobilerun.cli.phone_number.AsyncMobilerun", no_network)
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2, result.output
    assert "two-letter country code" in result.output


def test_workspace_app_id_rejected_for_explicit_android_before_connection():
    result = CliRunner().invoke(
        cli,
        [
            "device",
            "app",
            "install",
            "--android",
            "--device",
            "offline",
            "--app-id",
            "workspace-id",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "Pass a local APK path" in result.output
