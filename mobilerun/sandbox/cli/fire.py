"""Trigger an invocation without waiting for execution."""

import json
from pathlib import Path
from typing import Any

import click

from mobilerun.cli.base import render
from mobilerun.cli.base.billing import invoke_with_billing
from mobilerun.cli.base.run import coro

from ..billing import resolve_billing
from .helpers.deployment_argument import DeploymentArgument
from .helpers.options import billing_option, json_option, source_file, yes_option


def _invalid_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number")


def _payload(input_json: str | None, input_file: Path | None) -> dict[str, Any]:
    if input_json is not None and input_file is not None:
        raise click.UsageError("Choose either --input or --input-file, not both.")
    if input_file is not None:
        try:
            input_json = input_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise click.UsageError("Cannot read --input-file as UTF-8.") from exc
    if input_json is None:
        return {}
    message = "Sandbox input must be a valid JSON object."
    try:
        payload = json.loads(input_json, parse_constant=_invalid_constant)
        if not isinstance(payload, dict):
            raise ValueError
        # Python also decodes overflowing exponents as infinity.
        json.dumps(payload, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise click.UsageError(message) from exc
    return payload


@click.command("fire")
@click.argument("name", cls=DeploymentArgument, requires_consent=True)
@click.option("--input", "input_json", metavar="JSON", help="Input as a JSON object.")
@click.option(
    "--input-file",
    type=source_file,
    metavar="FILE",
    help="Read input from a JSON file.",
)
@billing_option
@yes_option
@json_option
@coro
async def fire_command(
    name: str,
    input_json: str | None,
    input_file: Path | None,
    billing: str | None,
    yes: bool,
    as_json: bool,
) -> None:
    """Trigger a sandbox run without waiting for its result."""
    from mobilerun.sandbox.execution import fire_remote

    mode = resolve_billing(billing)
    payload = _payload(input_json, input_file)
    result, _ = await invoke_with_billing(
        lambda attempt: fire_remote(name, payload, billing=attempt),
        mode,
        yes=yes,
        confirm_paid=f"Fire sandbox endpoint {name!r}",
    )
    invocation_id = result["invocation_id"]
    if as_json:
        click.echo(json.dumps({"invocation_id": invocation_id}))
    else:
        render.success(f"Fired invocation {invocation_id}")
