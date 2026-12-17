"""Replay a credential-reference macro on an existing running cloud phone.

Open Amazon's sign-in page first. The demo fills its email field but does not
submit. Do not record the screen while entering real credentials.
"""

import asyncio
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mobilerun_core import AsyncDevice  # noqa: E402

from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.transport.client import core_session  # noqa: E402
from mobilerun.core.credentials import DictCredentials  # noqa: E402
from mobilerun.macro import MacroPlayer, load_macro  # noqa: E402
from tests.support.devices import FakeDriver, fake_device  # noqa: E402

DEVICE_ID: str | None = (
    "b3fa59ef-25c0-44eb-8e7c-8f568db53a5c"  # None selects the first running phone.
)
CREDENTIAL_NAME = "demo-login"  # Also update the credential name in the macro file.
USERNAME = "demo-user@example.com"
PASSWORD = "demo-password-123"
MACRO_PATH = Path(__file__).parent / "macros" / "amazon_credential_macro.jsonl"


async def replay(device: AsyncDevice) -> None:
    """Replay only when the recorded tap still falls inside the Amazon field."""
    vault = DictCredentials(
        {None: {CREDENTIAL_NAME: {"username": USERNAME, "password": PASSWORD}}},
        device=device,
    )
    print("Stored demo login in DictCredentials (in memory).")
    try:
        for entry in await vault.list_metadata():
            print(f"Loaded {entry['name']}: {', '.join(entry['fields'])}")
        steps = load_macro(MACRO_PATH)
        print("Loaded prerecorded Amazon credential macro.")
        observation = await device.observe()
        if observation.focused_app != "com.amazon.mShop.android.shopping":
            raise RuntimeError("Open the Amazon sign-in page before running this demo.")
        field = next(
            (
                element
                for element in observation.elements or ()
                if element.resource_id == "ap_email_login"
                and element.bounds is not None
            ),
            None,
        )
        if field is None or field.bounds is None:
            raise RuntimeError(
                "Amazon email field not found; open its sign-in page first."
            )
        left, top, right, bottom = field.bounds
        if not (left <= 539 < right and top <= 347 < bottom):
            raise RuntimeError(
                "Amazon email field moved; update the prerecorded macro."
            )
        player = MacroPlayer(device, extensions=[vault])
        await player.replay_macro(steps)
        print(f"Replayed {player.executed_steps} macro steps; no form was submitted.")
        assert (
            PASSWORD not in MACRO_PATH.read_text()
            and USERNAME not in MACRO_PATH.read_text()
        )
    finally:
        await vault.close()


async def run_offline() -> None:
    """Replay the same file against a fake Amazon field with no network."""

    driver = FakeDriver(
        ui_tree={
            "phone_state": {"packageName": "com.amazon.mShop.android.shopping"},
            "a11y_tree": [
                {
                    "className": "EditText",
                    "resourceId": "ap_email_login",
                    "isEditable": True,
                    "isFocused": True,
                    "boundsInScreen": {
                        "left": 65,
                        "top": 291,
                        "right": 1013,
                        "bottom": 404,
                    },
                }
            ],
        }
    )
    async with fake_device(driver=driver) as device:
        await replay(device)
    assert [
        (name, args)
        for name, args, _ in driver.calls
        if name in {"tap", "input_text", "press_button"}
    ] == [
        ("tap", (539, 347)),
        ("input_text", (PASSWORD,)),
    ]


async def main() -> None:
    """Use an existing running cloud phone without creating or resuming one."""
    async with core_session(hitl_gate=cli_hitl_gate(yes=True)) as run:
        phones = await run.list_cloud_devices()
        selected = next(
            (
                phone
                for phone in phones
                if phone.state == "ready"
                and (DEVICE_ID is None or phone.device_id == DEVICE_ID)
            ),
            None,
        )
        if selected is None:
            inventory = (
                ", ".join(f"{p.device_id} ({p.state})" for p in phones) or "none"
            )
            raise RuntimeError(
                f"No matching running cloud phone. Devices: {inventory}. "
                "Start one with `mobilerun device cloud resume ID`."
            )
        print(f"Using cloud phone: {selected.device_id}")
        device = await run.connect(selected.device_id, backend="cloud")
        await replay(device)
        observation = await device.observe(screenshot=False)
        if not any(
            element.resource_id == "ap_email_login" and PASSWORD in (element.text or "")
            for element in observation.elements or ()
        ):
            raise RuntimeError("Amazon email field does not contain the demo input.")
        print("Verified in the UI tree: ap_email_login contains the demo input.")


if __name__ == "__main__":
    asyncio.run(main())
