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


from mobilerun_core import LocalDevices, LocalSetup  # noqa: E402
from mobilerun_core.domains import (  # noqa: E402
    DictCredentials,
    list_credentials,
    type_credential,
)

from mobilerun.cli.base.vault_store import VaultStore  # noqa: E402
from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.transport.client import (  # noqa: E402
    cloud_client,
)
from tests.support.demo_cli import add_mode, run_live  # noqa: E402
from tests.support.devices import FakeDriver, fake_device  # noqa: E402
from tests.support.settings_search import focus_settings_search  # noqa: E402

# The owner types a credential only into its own app: the demo types into Settings.
PACKAGE = "com.android.settings"


async def main(serial: str | None = None) -> None:
    async with (
        cloud_client() as client,
        AsyncExitStack() as cleanup,
    ):
        serial = await LocalSetup().select_android(serial)
        device = await cleanup.enter_async_context(
            await LocalDevices(hitl_gate=cli_hitl_gate()).get(serial)
        )
        # Writes go through the CLI's vault store; typing goes through core.
        store = VaultStore()

        # Clean up even if the save is applied but the response is lost.
        name = f"mobilerun-demo-{uuid4().hex}"
        cleanup.push_async_callback(store.delete, PACKAGE, name)
        await store.save(PACKAGE, name, {"username": "demo-user"})
        # Core opens the one credential the demo selects, by its id.
        credential = await anext(
            c
            async for c in list_credentials(client, package_name=PACKAGE)
            if c.info and c.info.credential_name == name
        )
        print(
            f"{credential.package_name}: {credential.info.credential_name} ({', '.join(f.field_type for f in credential.info.fields)})"
        )
        await device.start_app("com.android.settings")
        cleanup.push_async_callback(device.key, "home")
        await device.wait(1)
        await focus_settings_search(device)
        await type_credential(device, credential, "username")
        state = await device.observe()
        if state.focused_text != "demo-user":
            raise RuntimeError("Demo username was not visible in the focused field")
        print(f"Field now contains: {state.focused_text}")


async def offline() -> None:
    driver = FakeDriver()
    async with fake_device(driver=driver) as device:
        driver.ui_tree["phone_state"]["packageName"] = PACKAGE
        vault = DictCredentials({PACKAGE: {"demo": {"username": "demo-user"}}})
        await type_credential(device, await vault.get(f"{PACKAGE}/demo"), "username")
        print(f"Offline demo typed username: {driver.calls[-1][1][0]}")


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode(parser)
    parser.add_argument("--serial", default=None, help="Local Android device serial")
    args = parser.parse_args(argv)
    return run_live(main(args.serial) if args.live else offline())


if __name__ == "__main__":
    sys.exit(cli())
