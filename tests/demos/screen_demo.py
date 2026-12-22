"""Read a prompt screen view with credential masking.

Run: python -m tests.demos.screen_demo
Needs: a connected local phone. Cost: free.
Masking has limits; see mobilerun/core/screen/README.md before sharing a view.
ScreenProvider is async, so this example uses AsyncMobilerun.
"""

import asyncio

from mobilerun_core import AsyncMobilerun

from mobilerun.core.credentials import DictCredentials
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.screen.options import ScreenOptions

# --- Change these ---
DEVICE_ID = "emulator-5554"
CREDENTIAL = "replace-with-a-local-credential"


async def main() -> None:
    # 1. Open a local phone and hold the credential that needs masking.
    credentials = DictCredentials({"login": CREDENTIAL})
    try:
        async with AsyncMobilerun() as run:
            phone = await run.devices.connect(DEVICE_ID, cloud=False)
            try:
                # 2. Read a concise prompt view with masking enabled.
                screen = ScreenProvider(
                    phone,
                    options=ScreenOptions(detail="concise"),
                    resources=[credentials],
                    mask=True,
                )
                snapshot = await screen.observe(screenshot=False)
                # Other screen content can still be sensitive; do not print it.
                print(f"Prompt view captured: {bool(snapshot.ui.formatted_text)}")
                print(f"Masked marker present: {'***' in snapshot.ui.formatted_text}")
            finally:
                # 3. Disconnect the borrowed phone.
                await phone.aclose()
    finally:
        await credentials.aclose()


asyncio.run(main())
