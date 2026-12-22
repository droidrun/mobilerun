"""Inject core handles into async device CLI commands."""

import sys
from contextlib import redirect_stdout
from functools import update_wrapper
from inspect import signature
from typing import Any, Literal

import click
from mobilerun_core import AsyncDevice, CloudDeviceHandle

from mobilerun.cli.base.menu import is_interactive
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.selection import open_client
from mobilerun.cli.utils.connection.default import device_target
from mobilerun.cli.utils.connection.device import connect_device, pick_device
from mobilerun.config.loader import ConfigLoader
from mobilerun.config.settings import KIND_FLAGS
from mobilerun.models.cli import Command, Handler


def _command(handler: Handler, *, mode: Literal["device", "cloud", "run"]) -> Command:
    @coro
    async def invoke(*, base_url: str | None, **kwargs: Any) -> None:
        kwargs.pop("yes", None)
        if mode == "run":
            async with open_client(base_url=base_url) as run:
                await handler(run=run, **kwargs)
            return

        arg, flag = kwargs.pop("device_arg"), kwargs.pop("device_option")
        if arg and flag and arg != flag:
            raise click.UsageError(
                "DEVICE and --device refer to different devices; choose one."
            )
        kinds = [kind for kind in KIND_FLAGS if kwargs.pop(f"device_{kind}", False)]
        if len(kinds) > 1:
            raise click.UsageError("Choose at most one device type flag.")
        kind = "cloud" if mode == "cloud" else next(iter(kinds), None)
        config = ConfigLoader.load(kwargs.pop("device_config")).device
        identifier, kind = device_target(arg or flag, config, kind)
        if not identifier and not is_interactive():
            raise click.UsageError(
                "Pass DEVICE or --device, or set a default with `mobilerun device set-default`."
            )

        async with open_client(base_url=base_url, cloud=kind == "cloud") as run:
            discovered = None
            if not identifier:
                with redirect_stdout(sys.stderr):
                    selection = await pick_device(run, kind)
                identifier, discovered = selection.id, selection.backend
            device: CloudDeviceHandle | AsyncDevice
            if mode == "cloud":
                device = run.devices.get_cloud(identifier)
            else:
                device = await connect_device(run, identifier, kind, config, discovered)
            if "run" in signature(handler).parameters:
                await handler(device=device, run=run, **kwargs)
            else:
                await handler(device=device, **kwargs)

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
        for short, kind in zip("aicv", KIND_FLAGS, strict=True):
            command = click.option(
                f"-{short}", f"--{kind}", f"device_{kind}", is_flag=True
            )(command)
    command = click.option("--base-url", help="Cloud API base URL")(command)
    return click.option(
        "--yes", "-y", is_flag=True, help="Approve this command without prompting."
    )(command)


def device_command(handler: Handler) -> Command:
    """Inject a connected core AsyncDevice as ``device``."""
    return _command(handler, mode="device")


def cloud_command(handler: Handler) -> Command:
    """Inject a borrowed core CloudDeviceHandle as ``device``."""
    return _command(handler, mode="cloud")


def run_command(handler: Handler) -> Command:
    """Inject a core AsyncMobilerun as ``run``, without choosing a device."""
    return _command(handler, mode="run")
