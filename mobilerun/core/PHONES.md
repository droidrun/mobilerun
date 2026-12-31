# Connect and control phones

Start with the [cloud quickstart](../../README.md#cloud-phone-for-ai-agents)
or use your own phone below. Android and iOS share a device interface, but
actions vary by platform and backend. Check `phone.supports(verb)` when needed.

## Android over USB or an emulator

Make sure Android SDK `platform-tools` is on your `PATH`. Start an Android
emulator or connect your own phone. For a USB connection, enable USB debugging,
plug in the phone, and accept the debugging prompt.

Run the first command to find the serial. Replace `SERIAL` with that value in
the second command to install Portal once so Mobilerun can read screen labels:

```bash
mobilerun device list
mobilerun device setup SERIAL
```

Replace `emulator-5554` with your serial. `tap_text` finds a visible label
instead of relying on coordinates that can change with screen size.

```python
from mobilerun_core import BlockingDevice, LocalDevices

phone = BlockingDevice.get(LocalDevices(), "emulator-5554")
phone.start_app("com.android.settings")
if phone.wait_for_text("Network"):
    phone.tap_text("Network")
    phone.scroll("down")
    phone.key("back")
image = phone.screenshot()
phone.close()
```

## Android over Wi-Fi

Enable Wireless debugging on the phone. For first-time pairing, choose **Pair device with pairing code** and enter the code when ADB prompts. Then connect using the address on the main Wireless debugging screen; its port differs from the pairing port.

```bash
adb pair HOST:PAIRING_PORT
mobilerun device set-default HOST:PORT
```

## Android over Portal HTTP

Enable the HTTP server in the Android Portal app. On a trusted network, use
the phone's address and the required token from Portal's main screen.

```python
from getpass import getpass
from mobilerun_core import BlockingDevice, LocalDevices

phone = BlockingDevice.get(
    LocalDevices(), "http://PHONE_IP:8080", platform="android", token=getpass("Portal token: ")
)
print(phone.device_id)
phone.close()
```

## iPhone over USB

Connect the iPhone by USB and start [mobilerun-ios](https://github.com/droidrun/mobilerun-ios-releases) with `mobilerun-ios --local UDID`. Connect to the local endpoint below. For an iOS Simulator running Portal, use port `6643` instead.

```python
from mobilerun_core import BlockingDevice, LocalDevices

phone = BlockingDevice.get(LocalDevices(), "http://localhost:8080", platform="ios")
print(phone.device_id)
phone.close()
```

## Control from the CLI

Use a serial or cloud ID for `DEVICE`. The Settings package is Android-only.
Focus a text field before typing. Screenshots and UI trees can contain secrets.

```bash
mobilerun device app start com.android.settings DEVICE
mobilerun device input tap 100 200 DEVICE
mobilerun device input type "hello" DEVICE
mobilerun device screen screenshot DEVICE
mobilerun device screen ui DEVICE
```

Save a default with `mobilerun device set-default DEVICE` to omit the target.
See the [CLI guide](../cli/README.md) and [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference).

## Several cloud phones

Repeat [cloud creation](../../README.md#cloud-phone-for-ai-agents) for each
additional phone. Phone time and proxy traffic can cost money. Set
`MOBILERUN_API_KEY` and make sure Settings is visible on each home screen.

```python
from mobilerun_core import BlockingDevice, Devices

for device_id in ["DEVICE_1", "DEVICE_2", "DEVICE_3"]:
    phone = BlockingDevice.get(Devices(), device_id)
    phone.tap_text("Settings")
    phone.close()
```

Closing a connection does not stop a phone. [Clean up](../../README.md#cloud-phone-for-ai-agents)
only the phones and proxies you created.

## Async connections

Recordings, macros, credentials and masking use the async API. Run top-level
`await` in a notebook or `python -m asyncio`. For local Android, open with
`phone = await LocalDevices().get("emulator-5554")` and close with
`await phone.aclose()`. For a cloud phone, keep both handles open until the
last action finishes. This closes both even on errors:

```python
from mobilerun_core import Devices

async with Devices() as devices, await devices.get("DEVICE_ID") as phone:
    await phone.observe()
```

## Upgrading from 1.0

Check your pins and add-ons against the [2.0 migration table](../../CHANGELOG.md#upgrading-to-20).
Core 3 removes `AsyncMobilerun`; use `Devices` or `LocalDevices` instead.
`AsyncDevice` remains a deprecated alias of `Device`. Cloud and macro results
store a class name in `ExecutionResult.device`, which may change between Core
versions. Read `phone.device_id` for the actual identifier. [Functions bindings](../addons/README.md#functions) are optional.

When a cloud resource accepts `client=`, the supplied SDK client selects the
account and endpoint. Passing `api_key=` or `base_url=` alongside it emits a
`DeprecationWarning`, even for empty strings. Omit those overrides and close
the client yourself when finished.
