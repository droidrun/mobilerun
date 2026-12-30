# End-to-end examples

[Connect a cloud phone](../../README.md#cloud-phone-for-ai-agents) first.
Choose the CLI or Python for each example. For Python, set `MOBILERUN_API_KEY`
and run top-level `await` in a notebook or `python -m asyncio`.

Phone time, residential traffic, storage and hosted tasks use included
allowances first, then prepaid balances and permitted paid overage. Numbers
can require paid checkout. Check results before cleanup. Never delete a
borrowed resource or release a proxy another phone uses.

## Mobile QA with a cloud agent

Upload an Android APK, install it, then have the agent add a T-shirt to the
cart. Use a test account. The CLI asks before installing; use `--yes` for
unattended installs. Use the workspace App ID printed by the upload, not the
Android package name.

```bash
mobilerun workspace apps upload app.apk
mobilerun device app install --app-id APP_ID --device DEVICE_ID
mobilerun task run "Open Shop, sign in, add a T-shirt and check the cart shows 1 item" --device DEVICE_ID
mobilerun task trajectory TASK_ID
```

In Python, `expect` raises if the agent cannot confirm the cart count:

```python
from mobilerun import Workspace
from mobilerun_core import Devices
from mobilerun.core.operator import CloudAgentOperator

async with Devices() as devices, await devices.get("DEVICE_ID") as phone:
    app = await Workspace().upload_app("app.apk")
    await phone.install_app(app.identity)
    agent = CloudAgentOperator()
    result = await agent.do(phone, "Open Shop, sign in, add a T-shirt to the cart")
    print(result.success)
    await agent.expect(phone, "The cart shows 1 item")
```

**An upload can update an existing library app.** Only if this example created
a new entry, remove it when finished with `mobilerun workspace apps remove APP_ID`
or `await Workspace().delete_app(app.resource_id)`. This does not uninstall it
from the phone. See [workspace assets](WORKSPACE.md).

## Mobile scraping: check prices by country

Use a regional proxy to compare prices in an app without an API. These
commands buy a German residential proxy and create a metered phone:

```bash
mobilerun proxy create --country DE --type residential
mobilerun device cloud create --country DE --plan minute --proxy PROXY_ID
```

Read a price from the German storefront:

```bash
mobilerun task run "Find the price of a T-shirt on Amazon Germany" --device DEVICE_ID
mobilerun task trajectory TASK_ID
```

Or request separate fields for the product, price and currency:

```python
from pydantic import BaseModel
from mobilerun_core import Devices
from mobilerun.core.operator import CloudAgentOperator

class Price(BaseModel):
    product: str
    price: str
    currency: str

async with Devices() as devices, await devices.get("DEVICE_ID") as phone:
    result = await CloudAgentOperator().do(
        phone, "Find the price of a T-shirt on Amazon Germany", output=Price
    )
    print(result.output)
```

Closing the connection leaves the phone running. Delete the temporary phone
and its data, then release the proxy created above:

```bash
mobilerun device cloud terminate DEVICE_ID
mobilerun proxy release PROXY_ID
```

## Sign up with a fresh phone number

Create a [number](phone_number/README.md#provision-a-number) for a test sign-up.
This may open paid checkout.

```bash
mobilerun number create --country US
```

In a second terminal, start listening **before** the app sends the SMS:

```bash
mobilerun number code NUMBER_ID
```

Back in the first terminal, run the task. Enter the code on the phone rather
than putting it in shell history or a task prompt. Replace `+1...` with the
assigned phone number.

```bash
mobilerun task run "Sign up in the Shop app with +1... and stop at the code screen" --device DEVICE_ID
```

Alternatively, record the start time in Python so the lookup includes a code
that arrived while the agent was working. Use only a test code you can share
with the hosted agent: the second task includes the code in its prompt.

```python
from datetime import datetime, timezone
from mobilerun_core import Devices, PhoneNumbers
from mobilerun.core.operator import CloudAgentOperator
from mobilerun.core.phone_number import wait_for_code

async with Devices() as devices, await devices.get("DEVICE_ID") as phone, PhoneNumbers() as numbers:
    number = await numbers.get("NUMBER_ID")
    agent = CloudAgentOperator()
    since = datetime.now(timezone.utc)
    await agent.do(phone, f"Sign up in the Shop app with {number.phone_number} and stop at the code screen")
    code = await wait_for_code(number, after=since)
    await agent.do(phone, f"Enter the code {code}")
```

Release only the number you created for this test: `mobilerun number release NUMBER_ID`.

## What agents do with a prompt

Select a demo for the full video.

**Book accommodation**

[![A mobile use agent looking for accommodation on a phone](../../assets/static-images/demo-apartment-search.gif)](https://youtu.be/VUpCyq1PSXw)

**Find trending content**

[![Mobilerun finding trending content](../../assets/static-images/demo-reddit-trends.gif)](https://youtu.be/7V8S2f8PnkQ)

**Generate business leads from Google Maps**

[![Mobilerun generating business leads with Google Maps on a cloud device](../../assets/static-images/google-maps.gif)](https://www.youtube.com/watch?v=CaL71WorysA)
