"""Read local credentials and type one into a focused Android field.

Run: python tests/demos/local_credentials_demo.py
Needs: an attached local Android device and a focused editable field.
Cost: free. No form is submitted. The temporary file is deleted.
Local credential and screen APIs are async; this script uses one async main.
"""

import asyncio
import os
import tempfile
from pathlib import Path

from mobilerun_core import AsyncMobilerun

from mobilerun.core.credentials import DictCredentials, EnvCredentials, FileCredentials
from mobilerun.core.screen import ScreenProvider

# --- Change these ---
DEVICE_SERIAL = None  # None selects an attached Android device.
PACKAGE = "com.example.app"
NAME = "demo-login"
VALUE = "demo-local-secret"  # Use a real secret only in a private environment.


async def main():
    # 1. Construct an in-memory provider and read a Secret, never its value.
    memory = DictCredentials({PACKAGE: {NAME: {"password": VALUE}}})
    secret = await memory.lookup(NAME, package_name=PACKAGE, field="password")
    print("Dictionary field loaded:", repr(secret))

    # 2. MOBILERUN_SECRET_LOGIN becomes an unscoped credential named LOGIN.
    environment = EnvCredentials()
    if "LOGIN" in environment.credential_names:
        await environment.lookup("LOGIN")
        print("Environment field loaded.")
    else:
        print("Set MOBILERUN_SECRET_LOGIN to try environment credentials.")

    # 3. Files must be private; fix a permissions error with chmod 600.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "credentials.yaml"
        path.write_text("login: demo-local-secret\n", encoding="utf-8")
        if os.name != "nt":
            path.chmod(0o644)
            try:
                FileCredentials(path)
            except PermissionError:
                print("File rejected: run chmod 600 on credential files.")
            path.chmod(0o600)
        file_credentials = FileCredentials(path)
        await file_credentials.lookup("login")
        print("Private file field loaded.")

        # 4. A masked screen view hides known values, but not raw observations,
        # raw targets, or sensitive content missed between separate screen reads.
        async with AsyncMobilerun() as run:
            serial = await run.local_setup.select_android(DEVICE_SERIAL)
            device = await run.connect(serial, backend="local-android-adb")
            observation = await device.observe(screenshot=False)
            if observation.focused_input is None:
                raise RuntimeError("Focus an editable field before running this demo.")
            screen = ScreenProvider(device, resources=[memory], mask=True)
            await screen.observe(screenshot=False)

            # 5. Type through the secret-safe action; do not print or submit it.
            await memory.type_secret(
                device, NAME, package_name=PACKAGE, field="password"
            )
            print("Typed the credential without submitting.")
        await file_credentials.aclose()
    await environment.aclose()
    await memory.aclose()

    # 6. The CLI has matching local list, save, update and delete commands.
    print("CLI: mobilerun credentials list --local")
    print("CLI: mobilerun credentials save --local")
    print("CLI: mobilerun credentials update --local")
    print("CLI: mobilerun credentials delete --local")


asyncio.run(main())
