"""Deploy a sandbox function from a script."""

import json
import shlex
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from mobilerun.cli.base import menu, render
from mobilerun.cli.base.billing import invoke_with_billing, require_consent_possible
from mobilerun.cli.base.prompts import SelectChoice, select_prompt_async
from mobilerun.cli.base.run import coro
from mobilerun.errors.cloud import BillingRequired
from mobilerun.models.billing import Billing

from ..billing import resolve_billing
from ..errors import TargetedBillingRequired
from .helpers.options import billing_option, json_option, source_file, yes_option
from .helpers.stderr_argument import StderrArgument

if TYPE_CHECKING:
    from ..models import DeploymentReceipt


async def _pick_device(*, as_json: bool, yes: bool) -> tuple[str | None, bool]:
    from mobilerun.cli.devices.utils.connection.discovery import discover_devices

    if not menu.is_interactive():
        raise click.UsageError(
            "Pass --device ID or --device-free for a scheduled deployment."
        )
    require_consent_possible(yes=yes)
    devices = await discover_devices(local=False, strict=True)
    # Disjoint choice values keep the device-free option distinct from device IDs.
    cloud = {
        f"device:{item.device_id}": item for item in devices if item.backend == "cloud"
    }
    choices = [
        SelectChoice(
            value,
            item.name or item.device_id,
            f"{item.device_id} · {item.state or 'unknown'}",
        )
        for value, item in cloud.items()
    ]
    choices.append(SelectChoice("device-free", "Device-free"))
    with redirect_stdout(sys.stderr) if as_json else nullcontext():
        selected = await select_prompt_async("Choose a cloud device", choices)
    if selected is None:
        click.echo("Cancelled.", err=True)
        click.get_current_context().exit(0)
    return (
        (None, True)
        if selected == "device-free"
        else (cloud[selected].device_id, False)
    )


def _sample_value(schema: dict[str, Any]) -> Any:
    """Illustrate the shape without publishing literal defaults or examples."""
    for key in ("anyOf", "oneOf"):
        if schema.get(key):
            return _sample_value(schema[key][0])
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        properties = schema.get("properties", {})
        return {
            key: _sample_value(properties.get(key, {}))
            for key in schema.get("required", [])
        }
    return (
        {"string": "", "integer": 0, "number": 0, "boolean": False, "array": []}.get(
            kind
        )
        if isinstance(kind, str)
        else None
    )


def _endpoint_contract(receipt: "DeploymentReceipt", schema: dict[str, Any]) -> None:
    endpoint = receipt.endpoint
    if endpoint is None:
        return
    base_url = endpoint.url.rsplit("/triggers/", 1)[0]
    sample = _sample_value(schema) or {}
    click.echo(
        f"Endpoint: POST {endpoint.url}\n"
        "Authorization: Bearer <YOUR_API_KEY> (use MOBILERUN_API_KEY)\n"
        "Idempotency-Key: <uuid> (optional)\n"
        "Content-Type: application/json\n"
        f"Example body: {json.dumps({'payload': sample})}\n"
        "HTTP 202 returns invocationId, enqueuedCount, and deduplicated, not the result.\n"
        f"Poll GET {base_url}/executions?flowId={receipt.flow_id}&invocationId=<invocationId>;\n"
        f"then GET {base_url}/executions/<executionId> for result.steps[].body.result.\n"
        f"List recent runs: mobilerun sandbox runs {shlex.quote(receipt.name)}"
    )


@click.command("deploy")
@click.argument("file", cls=StderrArgument, prompt_label="File", type=source_file)
@click.option("--device", metavar="ID", help="Use an existing cloud device.")
@click.option("--device-free", is_flag=True, help="Deploy without a device.")
@billing_option
@yes_option
@json_option
@coro
async def deploy_command(
    file: Path,
    device: str | None,
    device_free: bool,
    billing: str | None,
    yes: bool,
    as_json: bool,
) -> None:
    """Deploy a cloud function as an endpoint by default."""
    from mobilerun.sandbox.billing import check_deploy_billing
    from mobilerun.sandbox.deployment import deploy_file
    from mobilerun.sandbox.packaging import package, read_declaration

    if device is not None and device_free:
        raise click.UsageError("Choose either --device or --device-free, not both.")
    if device is not None and not device.strip():
        raise click.UsageError("--device requires a nonempty ID.")
    try:
        source = file.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise click.ClickException(f"Cannot read source: {file}") from exc
    declaration = read_declaration(file, source=source)
    if not device_free and device is None:
        device = declaration.device
        if device is None and declaration.schedule is not None:
            device, device_free = await _pick_device(as_json=as_json, yes=yes)

    target = f"device {device!r}" if device is not None else "device-free"
    summary = f"Deploy {declaration.name!r} ({target})"
    if declaration.schedule is not None:
        summary += f" on schedule {declaration.schedule!r}"

    async def authorize(attempt: Billing) -> None:
        try:
            await check_deploy_billing(attempt)
        except BillingRequired as exc:
            raise TargetedBillingRequired(exc, summary) from exc

    _, mode = await invoke_with_billing(
        authorize, resolve_billing(billing), yes=yes, confirm_paid=summary
    )
    artifact = package(file, source=source)

    receipt = await deploy_file(
        file,
        device=device,
        device_free=device_free,
        billing=mode,
        artifact=artifact,
    )
    if as_json:
        click.echo(json.dumps(receipt.to_dict()))
    else:
        render.success(f"{receipt.name} v{receipt.version}: {receipt.status}")
        fields = [("Function", receipt.function_id)]
        if receipt.flow_id:
            fields.append(("Flow", receipt.flow_id))
        render.kv(fields)
        _endpoint_contract(receipt, artifact.input_schema)
        for warning in receipt.warnings:
            render.warn(warning)
