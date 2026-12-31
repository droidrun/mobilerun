"""Inject core handles into async device CLI commands."""

from collections.abc import Callable, Coroutine
from functools import update_wrapper
from inspect import signature
from typing import Any, Literal

import click
from mobilerun_core import LocalSetup

from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.selection import open_client
from mobilerun.cli.devices.utils.approval import cli_approval
from mobilerun.cli.devices.utils.connection.default import device_target
from mobilerun.cli.devices.utils.connection.device import connect_device, pick_device
from mobilerun.cli.devices.utils.connection.telemetry import report_device_command
from mobilerun.clients.cloud.resources.base import CloudResource
from mobilerun.config.loader import ConfigLoader

Handler = Callable[..., Coroutine[Any, Any, None]]
Command = Callable[..., None]
_KIND_FLAGS = ("android", "ios", "cloud", "remote")


def _command(handler: Handler, *, mode: Literal["device", "cloud", "run"]) -> Command:
    @coro
    async def invoke(*, base_url: str | None, yes: bool, **kwargs: Any) -> None:
        parameters = signature(handler).parameters
        if "approve" in parameters:
            kwargs["approve"] = cli_approval(yes=yes)
        if mode == "run":
            if "base_url" in parameters:
                kwargs["base_url"] = base_url
            await handler(local=LocalSetup(), **kwargs)
            return

        arg, flag = kwargs.pop("device_arg"), kwargs.pop("device_option")
        if arg and flag and arg != flag:
            raise click.UsageError(
                "DEVICE and --device refer to different devices; choose one."
            )
        kinds = [kind for kind in _KIND_FLAGS if kwargs.pop(f"device_{kind}", False)]
        if len(kinds) > 1:
            raise click.UsageError("Choose at most one device type flag.")
        kind = "cloud" if mode == "cloud" else next(iter(kinds), None)
        config = ConfigLoader.load(kwargs.pop("device_config")).device
        identifier, kind = device_target(arg or flag, config, kind)
        if not identifier and not is_interactive():
            raise click.UsageError(
                "Pass DEVICE or --device, or set a default with `mobilerun device set-default`."
            )

        async with open_client(
            base_url=base_url,
            cloud=kind == "cloud",
            local_only=kind in ("ios", "android", "remote"),
        ) as run:
            discovered = None
            if not identifier:
                selection = await pick_device(run, kind)
                identifier, discovered = selection.id, selection.backend
            if mode == "cloud":
                assert run is not None
                with CloudResource._errors(f"Devices.{handler.__name__}"):
                    await handler(client=run, device_id=identifier, **kwargs)
            else:
                device = await connect_device(run, identifier, kind, config, discovered)
                try:
                    await handler(device=device, **kwargs)
                    report_device_command(device)
                finally:
                    await device.aclose()

    # Click reads the handler's help, name, and parameters from its wrapper.
    command = update_wrapper(invoke, handler)
    if mode != "run":
        command = click.argument("device_arg", required=False, metavar="[DEVICE]")(
            command
        )
        command = click.option("--device", "-d", "device_option", help="Device to use")(
            command
        )
        command = click.option(
            "--config", "device_config", type=click.Path(exists=True, dir_okay=False)
        )(command)
    if mode == "device":
        for short, kind in zip("aicv", _KIND_FLAGS, strict=True):
            command = click.option(
                f"-{short}", f"--{kind}", f"device_{kind}", is_flag=True
            )(command)
    command = click.option("--base-url", help="Cloud API base URL")(command)
    return click.option(
        "--yes", "-y", is_flag=True, help="Approve this command without prompting."
    )(command)


def device_command(handler: Handler) -> Command:
    """Inject a connected core Device as ``device``."""
    return _command(handler, mode="device")


def cloud_command(handler: Handler) -> Command:
    """Inject a guarded SDK client and phone ID."""
    return _command(handler, mode="cloud")


def run_command(handler: Handler) -> Command:
    """Inject local setup without opening a device."""
    return _command(handler, mode="run")
