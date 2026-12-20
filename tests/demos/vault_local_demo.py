"""Type the password from your vault entry `googleuberaccount` into Chrome on local Android.

The demo does not submit a form. Do not record the screen with real credentials.
"""

import asyncio
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from contextlib import AsyncExitStack  # noqa: E402

from mobilerun_core import LocalDevices  # noqa: E402
from mobilerun_core.domains import (  # noqa: E402
    list_credentials,
    ref,
)

from mobilerun.cli.devices.utils.approval import cli_hitl_gate  # noqa: E402
from mobilerun.clients.cloud.transport.client import (  # noqa: E402
    cloud_client,
)
from mobilerun.core.operator import Operator  # noqa: E402

DEVICE_SERIAL: str | None = None  # None selects the first ready local Android device.
CREDENTIAL_NAME = "googleuberaccount"
FIELD = "password"
URL_BAR = (500, 235)  # The address bar of Chrome on the demo device.


async def main() -> None:
    """Use a cloud vault entry on an existing local Android device."""
    print("Opening cloud session (log in with `mobilerun account login` if needed).")
    async with cloud_client() as client, AsyncExitStack() as stack:
        rows = [item async for item in list_credentials(client)]
        entry = next(
            (
                row
                for row in rows
                if row.info and row.info.credential_name == CREDENTIAL_NAME
            ),
            None,
        )
        fields = [f.field_type for f in entry.info.fields] if entry else []
        if FIELD not in fields:
            raise RuntimeError(
                f"Vault credential {CREDENTIAL_NAME!r} with field {FIELD!r} not found."
            )
        print(f"Loaded {entry.info.credential_name}: {', '.join(fields)}")
        local = LocalDevices(hitl_gate=cli_hitl_gate(yes=True))
        try:
            devices = [d.info() async for d in local.list()]
            serial = next(
                device.id
                for device in devices
                if device.state == "device"
                and (DEVICE_SERIAL is None or device.id == DEVICE_SERIAL)
            )
        except Exception as exc:
            raise RuntimeError(
                "No local Android device found; connect USB debugging or run `mobilerun device setup` once."
            ) from exc
        print(f"Using local Android device: {serial}")
        device = await stack.enter_async_context(await local.get(serial))
        try:
            await device.start_app("com.android.chrome")
        except Exception:
            raise RuntimeError(
                "Could not open Chrome; install Chrome on the device first."
            ) from None
        await device.wait(1)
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
        operator = Operator(extensions=[entry])
        operator.preflight(device)
        tools = {tool.name: tool for tool in operator.tools()}
        await device.tap(*URL_BAR)
        await tools["credential_type_field"].invoke(
            {"id": ref(entry).id, "field": FIELD}
        )
        print("Typed the password into the address bar; no form was submitted.")


if __name__ == "__main__":
    asyncio.run(main())
