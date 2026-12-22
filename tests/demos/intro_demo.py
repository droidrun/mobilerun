"""A five-minute device tour.

Run: python -m tests.demos.intro_demo
Needs: a local device or a Mobilerun login and an existing cloud phone.
Cost: connecting is free; an existing cloud phone may still incur charges.
Tapping changes the selected phone. No phone is created or terminated.
"""

from mobilerun_core import Mobilerun

# --- Change these ---
DEVICE_ID = "emulator-5554"  # Local serial or existing cloud phone ID.
CLOUD = False
TAP_X = 20
TAP_Y = 30

# 1. Open a run and list devices from the chosen source.
with Mobilerun() as run:
    devices = list(run.devices.list(scope="cloud" if CLOUD else "local"))
    print(f"Found {len(devices)} devices")

    # 2. Connect to a local or cloud phone without taking ownership.
    phone = run.devices.connect(DEVICE_ID, cloud=CLOUD)
    try:
        # 3. Observe without printing potentially private screen contents.
        observation = phone.observe()
        print(f"Observed {len(observation.elements or ())} elements")

        # 4. Tap a coordinate on the phone.
        phone.tap(TAP_X, TAP_Y)
        print("Tapped phone")
    finally:
        # 5. Disconnect, without terminating the phone.
        phone.close()

print("Next: mailbox_demo, phone_demo, proxy_demo, webhook_demo, screen_demo")
