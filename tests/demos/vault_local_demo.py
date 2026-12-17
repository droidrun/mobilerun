"""Type the password from your vault entry `googleuberaccount` into Chrome on local Android.

The demo does not submit a form. Do not record the screen with real credentials.
"""

import asyncio
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.transport.client import core_session  # noqa: E402
from mobilerun.core.credentials import CloudCredentials  # noqa: E402
from mobilerun.macro import MacroPlayer, load_macro  # noqa: E402

DEVICE_SERIAL: str | None = None  # None selects the first ready local Android device.
CREDENTIAL_NAME = "googleuberaccount"  # Also update the name in the macro.
PACKAGE = "com-ubercab"  # Set this to the vault package containing the credential.
FIELD = "password"
MACRO_PATH = Path(__file__).parent / "macros" / "vault_local_macro.jsonl"


async def main() -> None:
    """Use a cloud vault entry on an existing local Android device."""
    print("Opening cloud session (log in with `mobilerun account login` if needed).")
    async with core_session(hitl_gate=cli_hitl_gate(yes=True)) as run:
        vault = CloudCredentials(PACKAGE)
        try:
            entries = await vault.list_metadata()
            entry = next(
                (entry for entry in entries if entry["name"] == CREDENTIAL_NAME), None
            )
            if entry is None or FIELD not in entry["fields"]:
                raise RuntimeError(
                    f"Vault credential {CREDENTIAL_NAME!r} with field {FIELD!r} not found."
                )
            print(f"Loaded {entry['name']}: {', '.join(entry['fields'])}")
            try:
                devices = await run.local.list_android_devices()
                serial = next(
                    device.device_id
                    for device in devices
                    if device.state == "device"
                    and (DEVICE_SERIAL is None or device.device_id == DEVICE_SERIAL)
                )
            except Exception as exc:
                raise RuntimeError(
                    "No local Android device found; connect USB debugging or run `mobilerun device setup` once."
                ) from exc
            print(f"Using local Android device: {serial}")
            device = await run.connect(serial, backend="local-android-adb")
            try:
                await device.start_app("com.android.chrome")
            except Exception:
                raise RuntimeError(
                    "Could not open Chrome; install Chrome on the device first."
                ) from None
            await device.wait(1)
            steps = load_macro(MACRO_PATH)
            observation = await device.observe()
            if observation.focused_app != "com.android.chrome" or not any(
                item.resource_id == "com.android.chrome:id/url_bar"
                and item.bounds
                and item.bounds[0] <= 500 < item.bounds[2]
                and item.bounds[1] <= 235 < item.bounds[3]
                for item in observation.elements or ()
            ):
                raise RuntimeError(
                    "Chrome address bar not found at the recorded position; dismiss dialogs or update the macro tap."
                )
            typing_vault = CloudCredentials(PACKAGE, device=device)
            try:
                player = MacroPlayer(device, extensions=[typing_vault])
                await player.replay_macro(steps)
            finally:
                await typing_vault.close()
            print(
                f"Replayed {player.executed_steps} macro steps; no form was submitted."
            )
        finally:
            await vault.close()


if __name__ == "__main__":
    asyncio.run(main())
