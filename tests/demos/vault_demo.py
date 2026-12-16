"""Save, use and delete a demo cloud vault credential on a local Android device.

Vault access uses your cloud account; the local device is free. The demo opens
Settings search and types a demo username. Use --live to run against a device.
"""

import argparse
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.transport.client import core_session  # noqa: E402
from mobilerun.core.credentials import CloudCredentials, DictCredentials
from tests.support.demo_cli import add_mode, run_live  # noqa: E402
from tests.support.devices import FakeDriver, fake_device  # noqa: E402
from tests.support.settings_search import focus_settings_search  # noqa: E402

PACKAGE = "com.example.demo"


async def main(serial: str | None = None) -> None:
    async with (
        core_session(hitl_gate=cli_hitl_gate()) as run,
        AsyncExitStack() as cleanup,
    ):
        serial = await run.local.select_android(serial)
        device = await run.connect(serial, backend="local-android-adb")
        async for credential in CloudCredentials.list(PACKAGE):
            print(
                f"{credential['package']}: {credential['name']} ({', '.join(credential['fields'])})"
            )
        # Clean up even if the save is applied but the response is lost.
        name = f"mobilerun-demo-{uuid4().hex}"
        cleanup_vault = CloudCredentials(PACKAGE)
        cleanup.push_async_callback(cleanup_vault.close)
        cleanup.push_async_callback(cleanup_vault.delete, name)
        vault = await CloudCredentials.create(
            PACKAGE, name, {"username": "demo-user"}, device=device
        )
        cleanup.push_async_callback(vault.close)
        await device.start_app("com.android.settings")
        cleanup.push_async_callback(device.key, "home")
        await device.wait(1)
        await focus_settings_search(device)
        await vault.type_secret(name, package=PACKAGE, field="username")
        state = await device.observe()
        if state.focused_text != "demo-user":
            raise RuntimeError("Demo username was not visible in the focused field")
        print(f"Field now contains: {state.focused_text}")


async def offline() -> None:
    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        vault = DictCredentials(
            {PACKAGE: {"demo": {"username": "demo-user"}}}, device=device
        )
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(vault.close)
            await vault.type_secret("demo", package=PACKAGE, field="username")
        print(f"Offline demo typed username: {driver.calls[-1][1][0]}")


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    parser.add_argument("--serial", default=None, help="Local Android device serial")
    args = parser.parse_args(argv)
    return run_live(main(args.serial) if args.live else offline())


if __name__ == "__main__":
    sys.exit(cli())
