"""Raw SDK failures retain their diagnostics at the CLI boundary."""

import click
import httpx
import pytest
from click.testing import CliRunner
from mobilerun_sdk import APIConnectionError, APIStatusError, AuthenticationError


@pytest.mark.parametrize(
    ("error_type", "status", "debug"),
    [
        (APIStatusError, 503, False),
        (AuthenticationError, 401, False),
        (APIConnectionError, None, False),
        (APIStatusError, 503, True),
    ],
    ids=["status", "authentication", "connection", "debug"],
)
def test_core_sdk_failure_is_rendered_as_is(error_type, status, debug):
    from mobilerun.cli.base.menu import MenuGroup

    message = "SDK diagnostic message"
    request = httpx.Request("GET", "https://example.invalid/resource")
    if status is None:
        error = error_type(message=message, request=request)
    else:
        response = httpx.Response(status, request=request)
        error = error_type(message, response=response, body={"message": message})
    error.add_note("Created cloud resource ID: resource/123")

    @click.group(cls=MenuGroup)
    @click.option("--debug", is_flag=True)
    def cli(debug):
        pass

    @cli.command()
    def command():
        raise error

    result = CliRunner().invoke(cli, (["--debug"] if debug else []) + ["command"])
    assert result.exit_code == 1
    assert error_type.__name__ in result.stderr
    assert message in result.stderr
    assert "Created cloud resource ID: resource/123" in result.stderr
    assert ("Traceback" in result.stderr) is debug
    if status is not None and not debug:
        assert f"HTTP {status}" in result.stderr
