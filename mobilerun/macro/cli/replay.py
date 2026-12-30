"""Replay a recorded macro strictly, without agent dependencies."""

import asyncio
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import Any, NotRequired, TypedDict, TypeVar, Unpack, cast

import click
from mobilerun_core import LocalSetup
from mobilerun_core.domains import DictCredentials

from mobilerun.cli.base import render
from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.safety import SMS_BILLING, confirm_paid_action
from mobilerun.cli.devices.base.selection import open_client
from mobilerun.cli.devices.utils.approval import cli_approval
from mobilerun.cli.devices.utils.connection.default import device_target
from mobilerun.cli.devices.utils.connection.device import connect_device, pick_device
from mobilerun.cli.devices.utils.connection.telemetry import report_device_command
from mobilerun.cli.devices.utils.targets import classify_target
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.settings import get_settings
from mobilerun.core.credentials.store import LocalCredentialStore
from mobilerun.core.extensions import Extension
from mobilerun.core.operator import create_operator
from mobilerun.macro import MacroOperator, MacroStep, load_macro, resolve_macro_path
from mobilerun.macro.builder import _replay_snapshot
from mobilerun.macro.replay_actions import validate_action
from mobilerun.macro.settings import get_macro_settings
from mobilerun.macro.utils import configure_macro_logging
from mobilerun.models.results import ExecutionResult
from mobilerun.utils.screen.masking import masking_resources
from mobilerun.version import __version__

F = TypeVar("F", bound=Callable[..., Any])
_replay_confirmation: ContextVar[
    tuple[tuple[Path, list[MacroStep]], int, int | None] | None
] = ContextVar("macro_replay_confirmation", default=None)


class ReplayOptions(TypedDict):
    path: str
    target: str | None
    device_kind: NotRequired[str | None]
    tcp: NotRequired[bool | None]
    base_url: NotRequired[str | None]
    delay: float
    start_from: int
    max_steps: int | None
    debug: bool
    dry_run: bool
    state_timeout: float
    state_threshold: float
    config_path: str | None
    yes: NotRequired[bool]


def replay_options(command: F) -> F:
    """Add replay controls and confirm paid SMS before resolving a device target."""
    options = [
        click.argument("path", metavar="MACRO"),
        click.argument("target", metavar="[DEVICE]", required=False),
        click.option("--device", "-d", "device_option", help="Device to use."),
        *(
            click.option(f"-{short}", f"--{kind}", is_flag=True)
            for short, kind in zip(
                "aicv", ("android", "ios", "cloud", "remote"), strict=True
            )
        ),
        click.option("--tcp/--no-tcp", default=None, help="Use TCP for Android ADB."),
        click.option("--base-url", help="Cloud API base URL."),
        click.option(
            "--yes",
            "-y",
            is_flag=True,
            help="Approve possible SMS charges and Portal setup without prompting.",
        ),
        click.option(
            "--delay",
            "-t",
            default=lambda: get_macro_settings().MOBILERUN_MACRO_DELAY,
            type=click.FloatRange(min=0),
            help="Delay between actions (seconds)",
        ),
        click.option(
            "--start-from",
            "-s",
            default=1,
            type=click.IntRange(min=1),
            help="Start from step (1-based)",
        ),
        click.option("--max-steps", "-m", default=None, type=click.IntRange(min=0)),
        click.option(
            "--state-timeout",
            default=lambda: get_macro_settings().MOBILERUN_MACRO_STATE_TIMEOUT,
            type=click.FloatRange(min=0),
            show_default=True,
        ),
        click.option(
            "--state-threshold",
            default=lambda: get_macro_settings().MOBILERUN_MACRO_STATE_THRESHOLD,
            type=click.FloatRange(min=0, max=1),
            show_default=True,
        ),
        click.option("--debug", is_flag=True),
        click.option(
            "--dry-run", is_flag=True, help="Show actions without connecting a device"
        ),
        click.option(
            "--config", "config_path", default=None, help="Config file for credentials"
        ),
    ]
    for option in reversed(options):
        command = option(command)

    @wraps(command)
    def invoke(**options: Any) -> Any:
        path = resolve_macro_path(options["path"])
        steps = load_macro(path)
        snapshot = (path, steps)
        start_from, max_steps = options["start_from"], options["max_steps"]
        confirmation = None
        if not options["dry_run"]:
            for step in steps:
                validate_action(step)
            confirm_replay_sms(
                _selected_actions(steps, start_from, max_steps), yes=options["yes"]
            )
            confirmation = (snapshot, start_from, max_steps)

        target, device_option = options["target"], options.pop("device_option")
        if target and device_option and target != device_option:
            raise click.UsageError(
                "DEVICE and --device refer to different devices; choose one."
            )
        kinds = [
            kind for kind in ("android", "ios", "cloud", "remote") if options.pop(kind)
        ]
        if len(kinds) > 1:
            raise click.UsageError("Choose at most one device type flag.")
        options["target"] = target or device_option
        options["device_kind"] = next(iter(kinds), None)

        # Pass the checked rows, not a fresh read of the file after device selection.
        options["path"] = str(path)
        snapshot_token = _replay_snapshot.set(snapshot)
        confirmation_token = _replay_confirmation.set(confirmation)
        try:
            return command(**options)
        finally:
            _replay_confirmation.reset(confirmation_token)
            _replay_snapshot.reset(snapshot_token)

    return cast(F, invoke)


def _selected_actions(
    steps: list[MacroStep], start_from: int, max_steps: int | None
) -> list[MacroStep]:
    """Read the same step range as the player, with a one-based CLI start."""
    if start_from < 1 or (max_steps is not None and max_steps < 0):
        raise ValueError(
            "start_from must be at least 1 and max_steps cannot be negative"
        )
    end = None if max_steps is None else start_from - 1 + max_steps
    return steps[start_from - 1 : end]


def confirm_replay_sms(steps: Sequence[MacroStep], *, yes: bool) -> None:
    """Ask for consent if any of the selected steps may send paid SMS."""
    if yes is True:
        return
    count = 0
    for step in steps:
        if step.action.scope != "extension":
            continue
        name = step.action.arguments.get("name")
        # Extension roles are not recorded; a named .send may be SMS.
        if isinstance(name, str):
            owner, _, method = name.rpartition(".")
            if owner and method == "send":
                count += 1
    if count:
        asyncio.run(
            confirm_paid_action(f"Send {count} SMS", yes=False, billing=SMS_BILLING)
        )


@click.command(short_help="Replay strictly")
@click.option("--on-mismatch", type=click.Choice(["stop", "agent"]), default="stop")
@click.option("--provider", default=None)
@click.option("--model", default=None)
@click.option(
    "--mask",
    is_flag=True,
    help="Replace password fields and vault values in agent UI tree text, descriptions and hints "
    'with "***" '
    "and black out their screenshot areas. Otherwise secrets may be sent to the LLM.",
)
@click.option(
    "--mask-recording",
    is_flag=True,
    help="Replace password fields and vault values in recorded UI tree text, descriptions and hints "
    'with "***" '
    "and black out their screenshot areas. Otherwise secrets may be stored.",
)
@replay_options
def replay(
    on_mismatch: str,
    provider: str | None,
    model: str | None,
    mask: bool,
    mask_recording: bool,
    **options: Unpack[ReplayOptions],
) -> None:
    """Replay a macro name, folder, or pinned version file on DEVICE."""
    if (mask or mask_recording) and on_mismatch != "agent":
        raise click.UsageError(
            "--mask and --mask-recording require --on-mismatch agent."
        )
    if bool(provider) != bool(model):
        raise click.UsageError("Provide both --provider and --model, or neither")
    if on_mismatch == "agent" and not options["dry_run"]:
        handoff = click.get_current_context().meta.get("macro_agent_handoff")
        if handoff is None:
            raise click.UsageError(
                "Agent handoff requires the 'mobilerun macro replay' command"
            )
        masking = {}
        if mask:
            masking["mask"] = True
        if mask_recording:
            masking["mask_recording"] = True
        handoff(provider=provider, model=model, **masking, **options)
    else:
        run_replay(MacroOperator, **options)


def _action_summary(step: MacroStep) -> str:
    """Preview the operation without displaying snapshots or free-form payloads."""
    kind = step.action.name
    if kind in {"type_secret", "type", "extension_call"}:
        return kind
    fields = {
        "tap": ("x", "y"),
        "swipe": ("x1", "y1", "x2", "y2", "ms"),
        "drag": ("x1", "y1", "x2", "y2", "ms"),
        "wait": ("seconds",),
        "key": ("name_or_code",),
    }
    if kind not in fields and kind not in {"start_app", "stop_app"}:
        return "unknown"
    parts = [kind]
    for key in fields.get(kind, ()):
        value = step.action.arguments.get(key)
        if isinstance(value, (int, float)):
            parts.append(f"{key}={str(value)[:24]}")
    return " ".join(parts)


def run_replay(
    operator_type: Callable[..., MacroOperator],
    *,
    path: str,
    target: str | None,
    delay: float,
    start_from: int,
    max_steps: int | None,
    debug: bool,
    dry_run: bool,
    state_timeout: float,
    state_threshold: float,
    config_path: str | None,
    yes: bool = False,
    device_kind: str | None = None,
    tcp: bool | None = None,
    base_url: str | None = None,
    extensions: Sequence[object] | None = None,
    **operator_options: object,
) -> None:
    """Replay pinned rows after getting consent for any selected paid SMS sends."""
    if "macro_file" in operator_options:
        raise ValueError("Use path, not macro_file, to select a recording")
    configure_macro_logging(debug)
    snapshot = _replay_snapshot.get()
    if snapshot is None or str(snapshot[0]) != path:
        resolved = resolve_macro_path(path)
        snapshot = (resolved, load_macro(resolved))
    resolved, steps = snapshot
    selected = _selected_actions(steps, start_from, max_steps)
    if dry_run:
        for step in selected:
            click.echo(f"{step.i}: {_action_summary(step)}")
        return
    for step in steps:
        validate_action(step)
    confirmation = _replay_confirmation.get()
    if not (
        confirmation is not None
        and confirmation[0] is snapshot
        and confirmation[1:] == (start_from, max_steps)
    ):
        confirm_replay_sms(selected, yes=yes)
    config = ConfigLoader.load(config_path)
    settings = config.device if tcp is None else replace(config.device, use_tcp=tcp)
    identifier, kind = device_target(target, settings, device_kind)
    if not identifier and not is_interactive():
        raise click.UsageError(
            "Pass DEVICE or --device, or set a default with `mobilerun device set-default`."
        )

    async def execute() -> ExecutionResult[Any]:
        async with open_client(base_url=base_url) as run, AsyncExitStack() as stack:
            if identifier:
                selected_id, backend = identifier, None
            else:
                selected = await pick_device(run, kind)
                selected_id, backend = selected.id, selected.backend
            target_kind = classify_target(selected_id)
            android_adb = target_kind != "http" and (
                backend == "local-android-adb"
                or (backend is None and (kind or target_kind) == "android")
            )
            if (
                android_adb
                and settings.auto_setup
                and settings.portal_mode != "disabled"
            ):
                await cli_approval(yes=yes)("local.ensure_portal_ready")
                await LocalSetup().ensure_portal_ready(
                    selected_id, client_version=__version__
                )
            device = await connect_device(
                run,
                selected_id,
                "android" if android_adb else kind,
                settings,
                backend,
            )
            stack.push_async_callback(device.aclose)
            credentials = None
            use_config = extensions is None or (
                bool(extensions)
                and all(isinstance(item, Extension) for item in extensions)
            )
            configured = config.credentials if use_config else {}
            if configured.get("enabled"):
                credentials = LocalCredentialStore(
                    configured.get(
                        "file_path", str(get_settings().local_credentials_path)
                    )
                ).credentials()
            elif configured and "enabled" not in configured:
                credentials = DictCredentials(configured)
            selections = extensions
            if credentials is not None:
                configured_logins = [c async for c in credentials.list()]
                selections = [*(extensions or ()), *configured_logins]
            context = click.get_current_context(silent=True)
            params = context.params if context else operator_options
            if params.get("mask") or params.get("mask_recording"):
                try:
                    masking_resources(selections or (), mask=True)
                except ValueError as error:
                    raise click.ClickException(str(error)) from None
            operator = create_operator(
                operator_type,
                selections,
                start_from_step=start_from - 1,
                delay_between_actions=delay,
                state_timeout=state_timeout,
                state_threshold=state_threshold,
                **operator_options,
            )
            result: ExecutionResult[Any] = await operator.do(
                device, str(resolved), max_steps=max_steps
            )
            if result.success:
                report_device_command(device)
            return result

    token = _replay_snapshot.set(snapshot)
    try:
        result = asyncio.run(execute())
    finally:
        _replay_snapshot.reset(token)
    if not result.success:
        raise click.ClickException(result.answer or "Macro replay failed")
    render.success("Replay completed")
