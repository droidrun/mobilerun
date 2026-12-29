"""Choose a ready device and attach core to the selected target."""

from typing import get_args

import click
from mobilerun_core import BackendKind, Device, DeviceInfo, Devices, LocalDevices
from mobilerun_core.domains.cloud import CloudClient

from mobilerun.cli.base.prompts import SelectChoice, select_prompt_async
from mobilerun.cli.devices.utils.connection.discovery import discover_devices
from mobilerun.cli.devices.utils.labels import display_label
from mobilerun.cli.devices.utils.targets import classify_target
from mobilerun.config.user_config import DeviceConfig
from mobilerun.errors.cloud import CloudAuthRequired
from mobilerun.telemetry import capture
from mobilerun.telemetry.daily import claim_device_day

_ANDROID = {"local-android-adb", "local-android-http"}


async def pick_device(run: CloudClient | None, kind: str | None) -> DeviceInfo:
    """Select an existing device, preserving its backend."""
    if kind == "remote":
        raise click.UsageError("Pass a URL with --remote.")
    entries = []
    for info in await discover_devices(
        run=run,
        local=kind != "cloud",
        cloud=kind in (None, "cloud"),
        strict=kind == "cloud",
    ):
        backend = info.backend
        if (
            backend in ("cloud", "local-android-adb")
            and not info.ready
            and kind != "cloud"
        ):
            continue
        if kind == "ios" and backend != "local-ios-http":
            continue
        if kind == "android" and backend not in _ANDROID:
            continue
        entries.append(info)
    if kind is None:
        # Preserve the order of core's combined inventory.
        entries.sort(key=lambda info: info.backend != "cloud")
    if not entries:
        raise click.ClickException(
            "No devices found. Pass a DEVICE or run `mobilerun device setup`."
        )
    if len(entries) == 1:
        click.echo(f"Using {display_label(entries[0].id)}", err=True)
        return entries[0]
    # Index choices so equal public IDs (e.g. two backends on one host) stay distinct.
    choices = [
        SelectChoice(str(i), f"{display_label(info.id)} ({info.name or info.backend})")
        for i, info in enumerate(entries)
    ]
    try:
        picked = await select_prompt_async("Select a device", choices)
    except (KeyboardInterrupt, EOFError):
        raise click.exceptions.Exit(130) from None
    if picked is None:
        raise click.exceptions.Exit(0)
    return entries[int(picked)]


async def connect_device(
    run: CloudClient | None,
    identifier: str,
    kind: str | None,
    config: DeviceConfig,
    discovered: BackendKind | None,
) -> Device:
    """Connect using the selected backend and applicable device config."""
    device = await _open_device(run, identifier, kind, config, discovered)
    try:
        if claim_device_day():
            info = device.info()
            platform = info.platform.lower()
            capture(
                "cli_device_connected",
                {
                    "platform": (
                        platform if platform in ("android", "ios") else "unknown"
                    ),
                    "backend": (
                        info.backend if info.backend in get_args(BackendKind) else None
                    ),
                },
            )
    except Exception:
        pass
    return device


async def _open_device(
    run: CloudClient | None,
    identifier: str,
    kind: str | None,
    config: DeviceConfig,
    discovered: BackendKind | None,
) -> Device:
    target_kind = classify_target(identifier)
    is_url = target_kind == "http"
    if kind is None and discovered is None and is_url and identifier == config.serial:
        kind = (
            "remote" if config.control_backend == "visual-remote" else config.platform
        )
    backend = discovered
    if kind == "remote":
        if config.device_id and config.device_id != "auto":
            return await LocalDevices().get(
                config.device_id, backend="visual-remote", url=identifier
            )
        return await LocalDevices().get(identifier, backend="visual-remote")
    if kind == "ios":
        backend = "local-ios-http"
    elif kind == "android" and backend is None:
        backend = "local-android-http" if is_url else "local-android-adb"
    elif kind == "cloud":
        backend = "cloud"
    elif backend is None and target_kind == "android":
        backend = "local-android-adb"
    if backend in ("local-ios-http", "local-android-http"):
        platform = "ios" if backend == "local-ios-http" else "android"
        # The public ID of a discovered Portal endpoint omits dial credentials.
        # Discovery reads core's configured URL; let core read the same URL back.
        return await LocalDevices().get(
            backend=backend,
            id=None if discovered else identifier,
            token=config.resolve_auth_token(platform),
        )
    if backend == "local-android-adb":
        return await LocalDevices().get(
            identifier,
            backend=backend,
            portal_mode=config.portal_mode,
            use_tcp=config.use_tcp,
        )
    if is_url and backend is None:
        raise click.UsageError(
            "URL target: add --ios, --android (Portal HTTP), or --remote."
        )
    if run is None:
        raise CloudAuthRequired("No cloud API key found.")
    return await Devices(client=run).get(identifier)
