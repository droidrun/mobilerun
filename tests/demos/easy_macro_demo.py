"""Easy macro demo: record a macro, reset the phone, replay the macro.

Run `python tests/demos/easy_macro_demo.py [DEVICE]`.
Without DEVICE it uses the device saved by `mobilerun device set-default`.
"""

import click
from mobilerun_core import AsyncDevice

from mobilerun.cli.devices.base.device import device_command
from mobilerun.core.runs import ActionRecording
from mobilerun.macro import MacroPlayer, build_macro, load_macro

APP = "com.android.settings"
PAUSE = 1  # Seconds between steps, so you can watch the phone.


async def main(device: AsyncDevice) -> None:
    # 1. Create the macro: do a few basic actions while recording, then save them.
    async with ActionRecording(device) as recording:
        await device.start_app(APP)
        await device.wait(PAUSE)
        await device.swipe(500, 1500, 500, 500)
        await device.wait(PAUSE)
        recording.finish("succeeded")
    path = build_macro(recording.run_dir / "steps.jsonl", "easy-demo")
    click.echo(f"1. Recorded {recording.step_index} actions: {path}")

    # 2. Reset the phone: close the app and go home. This is not in the macro.
    await device.stop_app(APP)
    await device.key("home")
    await device.wait(PAUSE)
    click.echo("2. Reset the phone")

    # 3. Replay the saved macro.
    player = MacroPlayer(device)
    await player.replay_macro(load_macro(path))
    click.echo(f"3. Replayed {player.executed_steps} actions")


@click.command()
@device_command
async def cli(device: AsyncDevice) -> None:
    """Record a short Settings macro, reset the phone, and replay the macro."""
    await main(device)


if __name__ == "__main__":
    cli()
