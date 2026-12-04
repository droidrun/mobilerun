"""Record, build, and replay a macro.

Run `python -m tests.demos.macro_demo [--fake | --device ID]`.
Without a flag, use ANDROID_SERIAL, the saved device, or an interactive picker.
If no target is configured and the terminal is noninteractive, run offline.
"""

import asyncio
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import click  # noqa: E402
from mobilerun_core import (
    Action,
    AsyncDevice,
    DeviceDisconnectedError,
    PortalUnavailable,
)  # noqa: E402

from mobilerun.cli.base.menu import is_interactive  # noqa: E402
from mobilerun.cli.devices.base.device import device_command  # noqa: E402
from mobilerun.cli.devices.utils.connection.default import device_target  # noqa: E402
from mobilerun.cli.devices.utils.labels import display_label  # noqa: E402
from mobilerun.config.loader import ConfigLoader  # noqa: E402
from mobilerun.core.runs import ActionRecording  # noqa: E402
from mobilerun.core.screen import ScreenProvider  # noqa: E402
from mobilerun.macro import (
    MacroPlayer,
    MacroStep,
    build_macro,
    load_macro,
)  # noqa: E402
from mobilerun.models import RunStep  # noqa: E402
from mobilerun.models.screen import ScreenView  # noqa: E402
from tests.support.devices import fake_device  # noqa: E402


async def main(phone: AsyncDevice) -> None:
    """Record and replay a short Settings workflow on the supplied phone."""
    # ScreenProvider projects the native Observation into a redacted ScreenView.
    view: ScreenView = (await ScreenProvider(phone).observe(screenshot=False)).ui
    click.echo(f"Screen view: {len(view.elements)} elements")

    # The recorder uses core's before/after action hooks on the original device.
    async with ActionRecording(phone) as rec:
        await phone.key("home")
        await phone.start_app("com.android.settings")
        await phone.tap(200, 200)
        await phone.key("home")
        rec.finish("succeeded")
    steps_path = rec.run_dir / "steps.jsonl"
    click.echo(f"Recorded {rec.step_index} actions: {steps_path}")

    # Preview the same run-to-macro conversion that build_macro uses.
    with steps_path.open(encoding="utf-8") as rows:
        first = RunStep.model_validate_json(next(rows))
    action: Action = MacroStep.from_run_step(first).action
    path = build_macro(steps_path, "settings-demo")
    click.echo(f"Built macro: {path} (starts with {action.scope}:{action.name})")

    player = MacroPlayer(phone, delay_between_actions=0)
    await player.replay_macro(load_macro(path))
    click.echo(f"Replayed {player.executed_steps} actions")


@click.command()
@click.option("--device", help="Device to record and replay on.")
@click.option("--fake", is_flag=True, help="Run offline without opening a device.")
@click.pass_context
def cli(ctx: click.Context, device: str | None, fake: bool) -> None:
    """Record, build, and replay a short Settings macro."""
    if fake and device:
        raise click.UsageError("Use --fake or --device, not both.")
    target = None if fake else device_target(device, ConfigLoader.load().device)[0]
    if fake or (target is None and not is_interactive()):
        asyncio.run(offline())
        return
    try:
        ctx.invoke(live, device_option=device)
    except (DeviceDisconnectedError, PortalUnavailable, ConnectionError, TimeoutError):
        label = f"Device {display_label(target)}" if target else "Selected device"
        raise click.ClickException(
            f"{label} is not reachable; start it or run `mobilerun device connect`."
        ) from None


async def offline() -> None:
    async with fake_device() as phone:
        await main(phone)


@click.command()
@device_command
async def live(device: AsyncDevice) -> None:
    """Record and replay on a connected Android device with Settings installed."""
    await main(device)


if __name__ == "__main__":
    cli()
