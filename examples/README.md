# Examples

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/examples/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/examples/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/examples/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/examples/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/examples/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/examples/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/examples/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/examples/README.md)

End-to-end mobile QA, scraping and signup walkthroughs with cloud phones and agents.

## Prerequisites

Install `mobilerun`, [sign in to Mobilerun Cloud](../mobilerun/cli/README.md#cloud-phone), and provide a cloud phone ID where shown. For Python cloud connections, set [`MOBILERUN_API_KEY`](https://docs.mobilerun.ai/api-keys) and `MOBILERUN_BASE_URL=https://api.mobilerun.ai/v1` in your environment; a saved CLI login alone is not enough. Run Python snippets inside an async function. These examples use cloud resources: phone time, storage, proxies, numbers and AI tasks can incur charges after included allowances or require paid checkout. Review the [cloud lifecycle](../mobilerun/cli/README.md#cloud-phone) before running them.

Only delete or release resources you created. A connected existing phone is borrowed: closing its handle does not terminate it. Approve only the device actions required by each example.

Run each CLI walkthrough as its own Bash script, not in an interactive shell. Its `EXIT` trap then runs at the end of that script, including on errors, without overwriting another walkthrough's trap. Replace resource ID placeholders before running the relevant commands.

## Mobile QA with a cloud agent

Upload an Android app, install it, and ask a hosted agent to test the cart. **Paid cloud usage may apply.** Install Android SDK Build Tools and put `aapt` on `PATH`. Use a dedicated test package; the example checks its actual APK package ID and only uploads and deletes it if absent from the workspace. Do not run concurrent uploads of that package. Deletion does not uninstall the app from the phone.

```python
import re
import subprocess

from mobilerun import Workspace
from mobilerun_core import AsyncMobilerun
from mobilerun.core.operator.cloud import CloudAgentOperator

workspace = Workspace()
badging = subprocess.check_output(["aapt", "dump", "badging", "app.apk"], text=True)
match = re.search(r"^package: name='([^']+)'", badging, re.MULTILINE)
if not match or match.group(1) != "com.example.dedicatedtest":
    raise RuntimeError("Expected the dedicated test APK")
package_id = match.group(1)
if any(app.identity.app_id == package_id for app in await workspace.list_apps()):
    raise RuntimeError("Test package already exists in the workspace; do not overwrite it")
async with AsyncMobilerun(hitl_gate=lambda action, args: action == "device.install_app") as run:
    phone = await run.connect("DEVICE_ID")
    app = await workspace.upload_app("app.apk")
    try:
        await phone.install_app(app.identity)
        agent = CloudAgentOperator()
        result = await agent.do(phone, "Open Shop, sign in, add a T-shirt to the cart")
        print(result.success)
        await agent.expect(phone, "The cart shows 1 item")
    finally:
        await workspace.delete_app(app.resource_id)
```

See [workspace assets](../mobilerun/core/WORKSPACE.md) and [cloud agents](../mobilerun/core/operator/README.md).

For the CLI, first check `mobilerun workspace apps list` and verify the dedicated APK package is absent. Then upload it with `mobilerun workspace apps upload app.apk`, install with `mobilerun device app install --app-id APP_ID --device DEVICE_ID`, run `mobilerun task run "Open Shop, sign in, add a T-shirt to the cart" --device DEVICE_ID`, and inspect `mobilerun task trajectory TASK_ID`. In a shell, arrange cleanup immediately after upload, including on errors or interruption:

```bash
trap 'mobilerun workspace apps remove --yes APP_ID' EXIT
# Run the install, task and trajectory commands here.
```

Replace `APP_ID` with the newly uploaded workspace ID. Never remove an existing app.

## Mobile scraping: check prices by country

A German residential proxy and cloud phone let an agent read a storefront price into structured fields. **Phone time, proxy traffic and AI tasks may incur charges.**

```python
from pydantic import BaseModel
from mobilerun_core import AsyncMobilerun
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.core.proxy import CloudRotatingProxy

class Price(BaseModel):
    product: str
    price: str
    currency: str

proxy = await CloudRotatingProxy(country="DE")
try:
    async with AsyncMobilerun(hitl_gate=lambda action, args: action == "device.create_cloud") as run:
        phone = await run.create_cloud(country="DE", plan="minute", proxy=proxy.as_device_proxy())
        result = await CloudAgentOperator().do(
            phone, "Find the price of a T-shirt on Amazon Germany", output=Price
        )
        print(result.output)
    # The owned phone is terminated when the context exits, including on errors.
finally:
    await proxy.close()  # Release only this newly purchased proxy.
```

A proxy selected by existing ID is borrowed; do not release it. See [proxy ownership](../mobilerun/core/proxy/README.md).

CLI alternative: run `mobilerun proxy create --country DE --type residential`, then `mobilerun device cloud create --country DE --plan minute --proxy PROXY_ID`. After each successful creation, arrange cleanup before proceeding; replace the placeholders with the returned IDs:

```bash
trap 'mobilerun proxy release --yes PROXY_ID' EXIT
# Create the phone, then replace the trap so the phone is terminated first.
trap 'mobilerun device cloud terminate --yes DEVICE_ID; mobilerun proxy release --yes PROXY_ID' EXIT
mobilerun task run "Find the price of a T-shirt on Amazon Germany" --device DEVICE_ID
mobilerun task trajectory TASK_ID
```

Only terminate and release resources created for this walkthrough. A reused phone or proxy must not be included in the cleanup trap.

## Sign up with a fresh phone number

Rent a number and let the agent enter its SMS code. **Number rental and AI tasks may incur charges.** The number context releases the owned number on exit, including errors. This example borrows an existing phone.

```python
from datetime import datetime, timezone

from mobilerun_core import AsyncMobilerun
from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.core.phone_number import CloudPhoneNumber

async with AsyncMobilerun() as run:
    phone = await run.connect("DEVICE_ID")
    async with CloudPhoneNumber(country="US") as number:
        agent = CloudAgentOperator()
        since = datetime.now(timezone.utc)
        await agent.do(phone, f"Sign up in the Shop app with {number.phone_number} and stop at the code screen")
        code = await number.wait_for_code(after=since)
        await agent.do(phone, f"Enter the code {code}")
```

Do not print or store the code. Passing it in a task prompt exposes it to the hosted task; review task visibility and retention before using a real account. The number does not need to be attached to the phone to receive the SMS. See [phone numbers](../mobilerun/core/phone_number/README.md).

For CLI provisioning, use `mobilerun number create --country US`, then arrange `trap 'mobilerun number release --yes NUMBER_ID' EXIT` with the returned ID. Run the entire Python signup flow above, replacing `CloudPhoneNumber(country="US")` with `CloudPhoneNumber("NUMBER_ID")` to borrow that number. This captures `since` before the signup task starts, so an early SMS is not missed. Do not release a borrowed number.

To drive an existing fleet, connect to each borrowed phone in one context. Cloud usage may incur charges:

```python
from mobilerun_core import AsyncMobilerun

async with AsyncMobilerun() as run:
    for device_id in ["DEVICE_1", "DEVICE_2", "DEVICE_3"]:
        phone = await run.connect(device_id)
        await phone.key("home")
```

## Demo videos

Select a video for the full walkthrough.

**Book accommodation**

[![A mobile use agent looking for accommodation on a phone](../assets/static-images/demo-apartment-search.gif)](https://youtu.be/VUpCyq1PSXw)

**Find trending content**

[![Mobilerun finding trending content](../assets/static-images/demo-reddit-trends.gif)](https://youtu.be/7V8S2f8PnkQ)

**Generate business leads from Google Maps**

[![Mobilerun generating business leads with Google Maps on a cloud device](../assets/static-images/google-maps.gif)](https://www.youtube.com/watch?v=CaL71WorysA)
