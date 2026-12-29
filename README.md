<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/static-images/mobilerun-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./assets/static-images/mobilerun.png">
  <img src="./assets/static-images/mobilerun.png" width="560" alt="Mobilerun">
</picture>

<h3>Computer use for Android and iOS: give an AI agent a phone.</h3>

<p>
  An open source mobile agent framework for local and cloud phones.<br>
  Let an AI agent navigate any app from a plain-language goal: automate testing, sign-ups, and data collection.<br>
  Use the MCP server for Android and iOS phones from a chat, or script each tap in Python.
</p>

[![GitHub stars](https://img.shields.io/github/stars/droidrun/mobilerun?style=social)](https://github.com/droidrun/mobilerun/stargazers)
[![mobilerun.ai](https://img.shields.io/badge/mobilerun.ai-white)](https://mobilerun.ai)
[![Twitter Follow](https://img.shields.io/twitter/follow/mobilerun_ai?style=social)](https://x.com/mobilerun_ai)
[![Discord](https://img.shields.io/discord/1360219330318696488?color=white&label=Discord&logo=discord&logoColor=white)](https://discord.gg/ZZbKEZZkwK)
[![Telegram Support](https://img.shields.io/badge/Telegram-Support-26A5E4?logo=telegram&logoColor=white)](https://t.me/+_r43WkbbyiA1OGUy)
[![Benchmark](https://img.shields.io/badge/Benchmark-91.4﹪-white)](https://mobilerun.ai/benchmark)

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun) | 
[Español](https://zdoc.app/es/droidrun/mobilerun) | 
[Français](https://zdoc.app/fr/droidrun/mobilerun) | 
[日本語](https://zdoc.app/ja/droidrun/mobilerun) | 
[한국어](https://zdoc.app/ko/droidrun/mobilerun) | 
[Português](https://zdoc.app/pt/droidrun/mobilerun) | 
[Русский](https://zdoc.app/ru/droidrun/mobilerun) | 
[中文](https://zdoc.app/zh/droidrun/mobilerun)

[MCP](#mcp-server-for-android-and-ios) · [Connect a phone](#connect-a-phone) · [Features](#features) · [Examples](#examples) · [Extend](#extend-mobilerun) · [Documentation](https://docs.mobilerun.ai)

<img src="./assets/static-images/mobilerun-demo.gif" alt="An AI phone agent following a natural-language instruction on a phone screen" width="320">

</div>

## What does a phone use agent do?

Mobilerun is an open source framework for controlling real Android phones and iPhones, locally or in the cloud, built first for AI agents. Give a phone use agent a goal in plain language: it opens the app, reads the screen, and decides where to tap or what to type next. It can [test a shopping cart](#mobile-qa-with-a-cloud-agent) or [collect data from apps without an API](#mobile-scraping-check-prices-by-country). The same device API works without an LLM too: script taps and typing directly, or save a successful run as a [macro](#macros) and replay it.

Start with [one phone](#connect-a-phone) or run the same workflow across a fleet of devices. Each cloud phone can have its own identity:

- A [phone number](#phone-numbers) and [mailbox](#mailboxes) let the agent receive verification codes and [finish signing up](#sign-up-with-a-fresh-phone-number).
- [Saved credentials](#credential-vault) let a hosted agent sign back in without a password in the prompt.
- A [proxy](#proxies) gives the phone an IP address in a chosen region, so the agent can compare what the same app charges in different countries.

## Install

```bash
pip install mobilerun
```

Requires Python 3.11–3.13. In a uv project: `uv add mobilerun`.

Use [`mobilerun agent run`](#agent-tasks) with any installed operator. The `mobilerun-agents` add-on supplies the default operator.

## MCP server for Android and iOS

Give Claude access to a phone through the hosted MCP server. This command configures Claude Code and prints the sign-in step:

```bash
mobilerun mcp install --agent claude-code
```

Then ask the agent: *“Open Settings on the phone and turn on dark mode.”*

| Client | Setup |
| --- | --- |
| Claude Code | `mobilerun mcp install --agent claude-code` |
| Codex | To let Codex control an Android phone or iPhone, run `mobilerun mcp install --agent codex`, then `codex mcp login mobilerun`. The ChatGPT plugin also works in Codex. |
| Cursor | `mobilerun mcp install --agent cursor`, or the [Mobilerun plugin](https://cursor.directory/plugins/mobilerun) in Cursor Directory |
| OpenCode | `mobilerun mcp install --agent opencode` |
| ChatGPT | [Give ChatGPT access to a phone](https://chatgpt.com/plugins/plugin_asdk_app_6af1abbe3dcc81919b76acb7300887db) with the Mobilerun plugin. |

Add `--project` to install for one project only. The server runs phones in [Mobilerun Cloud](https://cloud.mobilerun.ai); phone and AI usage uses included credits first, then prepaid credits and permitted paid overage. See [MCP setup](mobilerun/mcp/README.md).

### Agent skills for mobile use

Install the agent skills for Mobilerun in Claude Code, Codex, OpenCode, or Cursor:

```bash
mobilerun skills install --all --agent claude-code
```

For mobile use straight from an editor, see the [mobile harness](https://github.com/droidrun/mobile-harness). More in [skills](mobilerun/skills/README.md).

## Connect a phone

For local Android automation, connect a phone or start an Android emulator. For iPhone automation, connect an iPhone over USB or use a cloud device. The later examples use a cloud phone.

### Local phone

Start an Android emulator. For the first run, `mobilerun device setup emulator-5554` installs Portal so the agent can read screen labels. With the Settings icon visible:

```python
from mobilerun_core import Mobilerun

phone = Mobilerun().connect("emulator-5554")   # -> Device wrapping AsyncAdbAndroidDevice
phone.tap_text("Settings")
```

### Connect your own phone

**Android over USB.** Enable USB debugging, plug in the phone, and accept the debugging prompt. Run `mobilerun device list` to find its serial. Replace `SERIAL` with that value; for screen labels, run `mobilerun device setup SERIAL` once.

```python
phone = Mobilerun().connect("SERIAL")
```

**Android over Wi-Fi (ADB).** Enable Wireless debugging on the phone. For first-time pairing, choose **Pair device with pairing code** and enter the code when ADB prompts. Then connect using the address on the main Wireless debugging screen; its port differs from the pairing port.

```bash
adb pair HOST:PAIRING_PORT
mobilerun device set-default HOST:PORT
```

**Android over Portal HTTP.** Enable the HTTP server in the Android Portal app. On a trusted network, use the phone’s address and the required token from Portal’s main screen:

```python
phone = Mobilerun().connect(url="http://PHONE_IP:8080", platform="android", token=portal_token)
```

**iPhone over iOS Portal.** Connect the iPhone by USB and start [mobilerun-ios](https://github.com/droidrun/mobilerun-ios-releases) with `mobilerun-ios --local UDID`. Connect to the local endpoint below. For an iOS Simulator running Portal, use port `6643` instead.

```python
phone = Mobilerun().connect(url="http://localhost:8080", platform="ios")
```

### Cloud phone for AI agents

Start with one cloud phone for AI agents, then add phones as needed without maintaining a device farm.

**1. Sign in**

```bash
mobilerun account login
```

Scan the QR code or open the link and enter the code. Step 2 buys a residential
proxy and a cloud phone, so approve full access or permissions that include
purchases. Run `mobilerun account status` to check the saved login.

**2. Create a phone**

```bash
mobilerun proxy create --country US --type residential                     # prints PROXY_ID
mobilerun device cloud create --name demo --plan minute --proxy PROXY_ID   # prints DEVICE_ID
```

An existing Connect proxy ID can be reused instead of creating one; `mobilerun proxy list` shows available proxies. Cloud phone creation requires a Connect proxy ID, not a custom proxy URL.

Run `create` again for every extra phone to build a fleet of devices.

Phone time and residential traffic use included allowances first, then prepaid balances and permitted paid overage.

**3. Connect to it**

Set [`MOBILERUN_API_KEY`](https://docs.mobilerun.ai/api-keys), then connect by ID. Available actions depend on the phone and backend:

```python
from mobilerun_core import Mobilerun

with Mobilerun() as run:
    phone = run.connect("DEVICE_ID")
    phone.tap_text("Settings")
```

To drive several phones, connect to each ID:

```python
with Mobilerun() as run:
    for device_id in ["DEVICE_1", "DEVICE_2", "DEVICE_3"]:
        run.connect(device_id).tap_text("Settings")
```

The CLI takes the same ID: `mobilerun device input tap 100 200 DEVICE_ID`.

**4. Stop or delete it**

| Goal | Command |
| --- | --- |
| Stop Cloud Android and keep its data | `mobilerun device cloud stop DEVICE_ID` |
| Delete the phone and its data | `mobilerun device cloud terminate DEVICE_ID` |

More in the [cloud devices guide](https://docs.mobilerun.ai/cloud-devices).
After terminating the phone, release the proxy only if it was created for this example and is no longer used: `mobilerun proxy release PROXY_ID`. Never release a reused proxy.

## Features

The examples use a connected cloud phone. `DEVICE` is its cloud phone ID. Capabilities vary by device and backend; Android-specific examples are labeled below.

| Feature | What it does |
| --- | --- |
| [Control](#control) | Tap, type, scroll, open apps, take screenshots, read the screen. |
| [Recordings](#recordings) | Save every action of a run, with screenshots before and after. |
| [Macros](#macros) | Replay a recorded run without an LLM. |
| [Credentials](#credentials) | Type a saved password by name; the value stays out of the script. |
| [Masking](#masking) | Hide saved secrets in screen views and recordings. |
| [Agent tasks](#agent-tasks) | A local or hosted agent completes a goal written in plain language. |
| [Phone numbers](#phone-numbers) and [mailboxes](#mailboxes) | Receive verification codes. |
| [Proxies](#proxies) | Give a cloud phone an IP address and country. |
| [Webhooks](#webhooks) | Send task results to a backend. |
| [Workspace](#workspace) | Keep apps and files ready for cloud phones. |
| [Credential vault](#credential-vault) | Let hosted agents sign in without seeing the password. |

### Control

The settings package below is Android-specific:

```python
phone.start_app("com.android.settings")
phone.tap_text("Network")
phone.type("hello")
phone.scroll("down")
phone.key("back")
image = phone.screenshot()
```

Every action is also a CLI command:

```bash
mobilerun device app start com.android.settings DEVICE
mobilerun device input type "hello" DEVICE
mobilerun device screen screenshot DEVICE
mobilerun device screen ui DEVICE
```

`tap_text` finds an element by its visible label, so scripts keep working across screen sizes. Full list in the [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference) and the [CLI guide](mobilerun/cli/README.md).

> [!NOTE]
> Recordings, macros, credentials, and masking use the async API. The examples below use top-level `await`: run them in a notebook or with `python -m asyncio`. For fragments that use `phone`, keep an async connection open with `async with`, as shown below under hosted resources.

### Upgrading from 1.0

This development version requires Core 3. Check your add-ons and dependency pins before upgrading.
Programs importing `AsyncMobilerun` or `AsyncDevice` from `mobilerun_core` still need Core 2.
The recording example below shows how to open a cloud phone with Core 3.
Cloud and macro results keep the device class name in `ExecutionResult.device`.
Core 3 may use different class names for the same device. Read `phone.id` for the actual identifier.
Functions bindings are [optional](#functions).

When a cloud resource accepts `client=`, the supplied SDK client selects the account and endpoint.
Passing `api_key=` or `base_url=` alongside it emits a `DeprecationWarning`, even for empty strings.
Omit those overrides and close the client yourself when finished.

### Recordings

Record device actions once to build a reusable [macro](#macros). The recorder captures actions made through the connected `phone` handle:

```python
from mobilerun_core import Devices
from mobilerun.core.runs import ScreenRecording

async with Devices() as devices, await devices.get("DEVICE") as phone:
    async with ScreenRecording(phone) as recorded:
        await phone.start_app("com.android.settings")  # Android
        recorded.finish("succeeded")
    print(recorded.run_dir)
```

`ScreenRecording` stores each action with the screen before and after it. `ActionRecording` stores the actions only. See [runs](mobilerun/core/runs/README.md).

### Macros

Turn a recording into a macro:

```python
from mobilerun.macro import build_macro

build_macro(recorded.run_dir / "steps.jsonl", "open-settings")
```

Put the phone back on the starting screen, then replay. No LLM, no tokens:

```bash
mobilerun macro replay open-settings DEVICE
```

Review recorded actions before replaying or sharing. See [macros](mobilerun/macro/README.md).

### Credentials

With a [private credentials file](mobilerun/core/credentials/README.md), focus the password
field in the intended app. The 1.0 vault supports lookup by name and masked capture.

```python
from mobilerun.core.credentials import FileCredentials
from mobilerun.core.screen import ScreenProvider

vault = FileCredentials("credentials.yaml", device=phone)
await vault.type_secret("login")
screen = ScreenProvider(phone, extensions=[vault], mask=True)
snapshot = await screen.observe(screenshot=True)
```

To select one login by its full ID, use the Core collection instead.
Core 3 applies stricter checks to the 1.0 vault as well. Both examples require a known
foreground app and a focused editable field. For a package-scoped local credential,
the foreground app must match its package. If a check fails, Core refuses to type.

```python
from mobilerun_core.domains import FileCredentials, type_credential

login = await FileCredentials("credentials.yaml").get("com.example.shop/login")
await type_credential(phone, login, "password")
```

Keep local YAML or JSON files private (`chmod 600` on POSIX). For hosted agents,
see [credential vault](#credential-vault).

### Masking

Framework vaults mask values they already hold. Pass them in `extensions=`.
For individual Core credentials, use `resources=` as shown below. Masked capture
rejects Core file handles and the framework's `CloudCredentials` before observation.
Core keeps cloud values private, so the framework cannot find them in ordinary text fields.
Individual Core cloud handles rely on password-field detection alone.

```python
from mobilerun_core.domains import EnvCredentials
from mobilerun.core.screen import ScreenProvider

login = await EnvCredentials().get("/login")
screen = ScreenProvider(phone, resources=[login], mask=True)
snapshot = await screen.observe(screenshot=True)
```

Masking is opt-in and has [limits](mobilerun/core/credentials/README.md#limits); `phone.screenshot()` always returns the raw screen.

The local agent add-on does not need a Mobilerun Cloud account. Hosted tasks and cloud resources do. Included allowances are used first; paid rentals require checkout and usage may incur permitted overage. Python fragments that use `phone` assume a connected async phone. Run the fragments inside an async context to close the handle even on errors:

```python
from mobilerun_core import Devices

async with Devices() as devices, await devices.get("DEVICE_ID") as phone:
    await phone.observe()
```

### Agent tasks

#### Local agent

The Framework provides `mobilerun agent run` (formerly `mobilerun run`).
List installed operators and inspect the default options without using a phone.

```sh
mobilerun plugins list
mobilerun agent run --help
```

With the [example echo plugin](mobilerun/addons/README.md#add-options-to-an-installed-operator)
and an Android emulator running as `emulator-5554`, try the following.
This operator works without `mobilerun-agents`.

```sh
mobilerun agent run --operator echo --help
mobilerun agent run "hello" --operator echo --uppercase --android -d emulator-5554
```

Put `--operator NAME` before plugin options. The CLI first selects the
operator, then parses its options. A plugin value like `-d` can otherwise
be mistaken for a device option during the first pass.

Omit `--operator` to select the operator named `agent`. With a compatible
`mobilerun-agents` add-on installed and configured, this may consume LLM tokens.

```sh
mobilerun agent run "Open Settings" --android -d emulator-5554 --steps 10
```

Each operator controls its own masking. Check the selected operator's help
before sending sensitive data. Use `--no-record` to disable recording.
The command prints the answer or failure reason, plus the step count and
recording path when available. Success goes to stdout (exit 0), failure to
stderr (exit 1). Ctrl-C exits with code 130.

The Python example below uses the configured `mobilerun-agents` add-on.

```python
from mobilerun_agents import MobilerunAgent
from mobilerun_core import LocalDevices


async def lookup_order(email: str) -> str:
    """Find the newest order for an email address."""
    return "A-17"


async with await LocalDevices().get("emulator-5554") as phone:
    agent = MobilerunAgent(tools=[lookup_order, phone.tap, phone.type])

    task = await agent.run(device=phone, task="Open the newest order")
    result = await task.wait()
    print(result.message)
```

Use `Tasks` when you want to list or look up several runs. With the same open
phone and configured agent:

```python
from mobilerun import Tasks

tasks = Tasks(device=phone, agent=agent)
task = await tasks.run(task="Open the newest order")
```

Everything you pass adds to the phone's standard actions. Name single
phone actions, such as `phone.tap`, to limit the phone to these. Include the whole phone in the list
to give it all the phone's actions. Pass your functions directly without a
decorator. If you have an open mailbox, you can include it in the same list:

```python
agent = MobilerunAgent(tools=[lookup_order, phone.tap, phone.type, mailbox])
```

A configured model may consume LLM tokens.

Try the [local Tasks guide](tests/demos/LOCAL_TASKS.md) to run a task offline, connect an Android phone, or plug in your own agent loop. The offline example needs no model, account or device.

#### Hosted agent

Let an AI agent control an Android phone or iPhone by describing the outcome. The hosted agent works through the screens:

```bash
mobilerun task run "Open Settings and turn on dark mode" --device DEVICE_ID
mobilerun task list --status running --json
mobilerun task trajectory TASK_ID
```

```python
from mobilerun.core.operator.cloud import CloudAgentOperator

agent = CloudAgentOperator()
result = await agent.do(phone, "Open Settings and turn on dark mode")
print(result.success, result.answer)

await agent.expect(phone, "Dark mode is on")
```

`task trajectory` shows every step the agent took. `expect` raises when the condition is not met. See [operators](mobilerun/core/operator/README.md).

Choose a [task model](https://docs.mobilerun.ai/tasks#model-selection) with `--model`, for example `--model mobilerun/mobile-agent-fast`. Add `--vision` for tasks that need to interpret images on screen. To run a task again on a schedule, add it as a step in a [Cloud routine](https://docs.mobilerun.ai/routines). An agent step uses a model on each run; [macro replay](#macros) repeats recorded device actions without one.

### Phone numbers

```bash
mobilerun number create --country US
mobilerun number code NUMBER_ID
mobilerun number release NUMBER_ID  # only a number created for this example
```

```python
from mobilerun_core import PhoneNumbers
from mobilerun.core.phone_number import wait_for_code

async with PhoneNumbers() as numbers:
    number = await numbers.get("NUMBER_ID")
    code = await wait_for_code(number)
# The number stays; release it with `mobilerun number release NUMBER_ID`.
```

| Option | CLI | What it does |
| --- | --- | --- |
| Included first | `number create --plan included` | Uses included quota, then rents. |
| Included only | `number create --plan included_only` | Uses included quota; never rents. |
| Rent | `number create --plan rent` | Always rents. |
| Existing ID | `number status NUMBER_ID` | Checks a number you already have. |

Omitting the plan uses the server default.

Use `numbers.get("NUMBER_ID")` to read an existing number.
Core's `PhoneNumbers.create()` is disabled.
Use `mobilerun number create` to provision a new number. Charges may apply.

See [numbers](mobilerun/core/phone_number/README.md).

### Mailboxes

```bash
mobilerun mailbox create
mobilerun mailbox code MAILBOX_ID
mobilerun mailbox release MAILBOX_ID  # only a mailbox created for this example
```

The 1.0 extension can still borrow an existing mailbox by ID. Closing it leaves that mailbox intact.

```python
from mobilerun.core.mailbox import CloudMailbox

async with CloudMailbox("MAILBOX_ID", client=sdk) as inbox:
    messages = await inbox.messages()
```

For a local operator, select a mailbox or just its code lookup method.
Use the operator while the collection is open.

```python
from mobilerun_core import Mailboxes
from mobilerun.core.operator import Operator

async with Mailboxes() as mailboxes:
    mailbox = await mailboxes.get("MAILBOX_ID")
    code = (await mailbox.wait_for_otp(sender="Example")).code
    agent = Operator(tools=[mailbox])  # mailbox_wait_for_otp and mailbox_messages
    limited = Operator(tools=[mailbox.wait_for_otp])  # mailbox_wait_for_otp only
```

| Option | CLI | What it does |
| --- | --- | --- |
| Included first | `mailbox create --plan included` | Uses included quota, then rents. |
| Included only | `mailbox create --plan included_only` | Uses included quota; never rents. |
| Rent | `mailbox create --plan rent` | Always rents. |
| Existing ID | `mailbox status MAILBOX_ID` | Inspect a mailbox before binding it. |

Omitting the plan uses the server default.

See [resource adapter](mobilerun/core/extensions/README.md#resources).

> [!NOTE]
> When payment is required, `mobilerun number create` opens checkout and waits (`--payment-timeout`).
> The Framework mailbox adapter raises `PaymentRequired` by default when checkout is needed.
> Core's `Mailboxes.create()` is disabled. Use `mobilerun mailbox create`
> to provision a new mailbox. Charges may apply.

### Proxies

```bash
mobilerun proxy create --country US --type residential
mobilerun proxy bind PROXY_ID DEVICE_ID
# After use, release only the proxy created above, not a reused proxy:
mobilerun proxy release PROXY_ID
```

Create the proxy with the CLI, then use its Connect ID from Python:

```python
from mobilerun_core import ConnectProxyRef

await phone.set_proxy(ConnectProxyRef("PROXY_ID"))
```

| Option | Create with | Runs on |
| --- | --- | --- |
| Standard residential | `proxy create --type residential` | Cloud phone; cloud phone creation |
| Dedicated residential | `proxy create --type dedicated_residential` | Cloud phone; cloud phone creation |
| Mobile | `proxy create --type mobile` | Cloud phone; cloud phone creation |
| Existing Connect ID | `ConnectProxyRef("PROXY_ID")` / `proxy bind PROXY_ID DEVICE_ID` | Cloud phone; cloud phone creation |
| Custom SOCKS5 | `mobilerun.core.proxy.socks5_from_url(...)` | Cloud phone |
| Custom HTTP | `await phone.set_proxy(HttpProxy(...))` | Local Android ADB |

See [proxies](mobilerun/core/proxy/README.md).

### Webhooks

Register an HTTPS endpoint, then send a signed test delivery:

```bash
mobilerun webhook register https://receiver.example/results
mobilerun webhook ping ENDPOINT_ID
```

```python
from mobilerun.core.webhooks import DEFAULT_WEBHOOK_EVENT, CloudWebhooks

hooks = CloudWebhooks()
registration = await hooks.register(
    "https://receiver.example/results", event_types=[DEFAULT_WEBHOOK_EVENT]
)
delivered, http_status = await hooks.ping(registration.endpoint.id)
```

Store the one-time signing secret (`registration.secret`) securely. See [webhooks](mobilerun/core/webhooks/README.md).

### Workspace

Upload an app or a file once to keep it available across cloud phones. The APK and `/sdcard` destination below are Android-specific:

```bash
mobilerun workspace apps upload app.apk
mobilerun workspace files upload photo.jpg
```

```python
from mobilerun import Workspace

workspace = Workspace()
file = await workspace.upload_file("photo.jpg")
await workspace.push_file(file, phone, "/sdcard/Download/photo.jpg")
```

See [workspace](mobilerun/core/WORKSPACE.md).

### Credential vault

Save a login to the cloud vault. Hosted agents receive a reference to it, never the value:

```bash
mobilerun credentials save com.example.shop login
```

```python
from mobilerun.core.credentials import CloudCredentials
from mobilerun.core.operator.cloud import CloudAgentOperator

# Uses the configured account and exposes the vault's package-scoped references.
# Hosted tasks can incur charges.
vault = CloudCredentials()
try:
    agent = CloudAgentOperator(tools=[vault])
    await agent.do(phone, "Sign in to the Shop app")
finally:
    await vault.close()
```

The existing `credentials` field carries package and credential names.
SDK 6.8.0 has no generic cloud task `extensions` field. Supplying individual
handles fails before task submission. If you need only one credential, select
that handle on a local operator. Passing a whole vault grants broader access.

| Source | Class / CLI | Works with | When to pick |
| --- | --- | --- | --- |
| Cloud vault | `tools=[vault]` / `credentials save` | Hosted tasks | Vault references. |
| Private local file | `FileCredentials` / `credentials save --local` | Local typing via Android Portal | Credentials stored in a private file. |
| Environment variables | `EnvCredentials` / `MOBILERUN_SECRET_` variables | Local typing via Android Portal | Credentials supplied by the environment. |

See [credentials](mobilerun/core/credentials/README.md).

## Examples

Python snippets use top-level `await`; unless shown otherwise, `phone` is an existing async cloud connection, closed as in [hosted resources](#agent-tasks).

### Mobile QA with a cloud agent

For mobile app testing on real devices, give an AI agent a journey and an expected result. This end-to-end testing example uses an AI agent for Android to sign in, add a T-shirt, and check that the cart contains one item.

```bash
mobilerun workspace apps upload app.apk  # prints the workspace App ID
mobilerun device app install --app-id APP_ID --device DEVICE_ID
mobilerun task run "Open Shop, sign in, add a T-shirt to the cart" --device DEVICE_ID
mobilerun task trajectory TASK_ID
mobilerun workspace apps remove APP_ID  # remove only the app uploaded above
```

The CLI asks for confirmation before installing the app. Use `--yes` for unattended installs.

```python
from mobilerun import Workspace
from mobilerun_core import Devices
from mobilerun.core.operator.cloud import CloudAgentOperator

async with (
    Devices() as devices,
    await devices.get("DEVICE_ID") as phone,
):
    app = await Workspace().upload_app("app.apk")
    await phone.install_app(app.identity)
    agent = CloudAgentOperator()
    result = await agent.do(phone, "Open Shop, sign in, add a T-shirt to the cart")
    print(result.success)
    await agent.expect(phone, "The cart shows 1 item")
```

Task and storage use included allowances first; prepaid AI credits and permitted paid overage may follow; remove the uploaded app when no longer needed.

### Mobile scraping: check prices by country

Mobile scraping can collect data from apps without an API. Here the AI phone agent reads a price from the German storefront and returns the product, price, and currency as separate fields.

```bash
mobilerun proxy create --country DE --type residential
mobilerun device cloud create --country DE --plan minute --proxy PROXY_ID
mobilerun task run "Find the price of a T-shirt on Amazon Germany" --device DEVICE_ID
mobilerun task trajectory TASK_ID
mobilerun device cloud terminate DEVICE_ID
mobilerun proxy release PROXY_ID
```

```python
from pydantic import BaseModel
from mobilerun_core import Devices
from mobilerun.core.operator.cloud import CloudAgentOperator

class Price(BaseModel):
    product: str
    price: str
    currency: str

async with Devices() as devices, await devices.get("DEVICE_ID") as phone:  # from `device cloud create`
    result = await CloudAgentOperator().do(phone, "Find the price of a T-shirt on Amazon Germany", output=Price)
    print(result.output)
# The phone keeps running until `mobilerun device cloud terminate DEVICE_ID`.
```

Phone time, residential traffic and AI usage use included allowances first, then prepaid balances and permitted paid overage.

### Sign up with a fresh phone number

Receive an SMS code and let the agent enter it.

```bash
mobilerun number create --country US
```

Start the code listener in a second terminal **before** running the sign-up task:

```bash
mobilerun number code NUMBER_ID
```

Back in the first terminal, run sign-up, then enter the code printed in the second terminal:

```bash
mobilerun task run "Sign up in the Shop app with +1... and stop at the code screen" --device DEVICE_ID
mobilerun task run "Enter the code CODE" --device DEVICE_ID
mobilerun number release NUMBER_ID
```

```python
from datetime import datetime, timezone

from mobilerun.core.operator.cloud import CloudAgentOperator
from mobilerun.core.phone_number import wait_for_code
from mobilerun_core import PhoneNumbers

async with PhoneNumbers() as numbers:
    number = await numbers.get("NUMBER_ID")
    agent = CloudAgentOperator()
    since = datetime.now(timezone.utc)
    await agent.do(phone, f"Sign up in the Shop app with {number.phone_number} and stop at the code screen")
    code = await wait_for_code(number, after=since)
    await agent.do(phone, f"Enter the code {code}")
```

Numbers use included capacity first or require paid checkout; tasks use included AI credits, then prepaid credits and permitted paid overage.

### What agents do with a prompt

Select a video for the full walkthrough.

**Book accommodation**

[![A mobile use agent looking for accommodation on a phone](assets/static-images/demo-apartment-search.gif)](https://youtu.be/VUpCyq1PSXw)

**Find trending content**

[![Mobilerun finding trending content](assets/static-images/demo-reddit-trends.gif)](https://youtu.be/7V8S2f8PnkQ)

**Generate business leads from Google Maps**

[![Mobilerun generating business leads with Google Maps on a cloud device](assets/static-images/google-maps.gif)](https://www.youtube.com/watch?v=CaL71WorysA)

## Functions

A Function is a small Python script with one typed entry point that the Mobilerun
platform runs for you, for example as a routine. Install the optional
[`mobilerun-functions`](https://pypi.org/project/mobilerun-functions/) package with its device bindings
to run the example below.

```bash
pip install 'mobilerun[functions]'
```

```python
from pydantic import BaseModel

from mobilerun_functions import script


class Input(BaseModel):
    name: str = "world"


class Output(BaseModel):
    message: str


@script
def main(input: Input) -> Output:
    return Output(message=f"Hello, {input.name}!")
```

A script imports only from `mobilerun_functions`. `@script` (Functions, the entry point a run executes) and `@tool` (this framework, an agent-callable `Extension` method) are separate: `@tool` never marks a Function entry point, and Mobilerun's own code never imports `mobilerun_functions`.

## Extend Mobilerun

Mobilerun is built from small parts that can be replaced or extended.

### Add a tool

An extension is a class. Every `@tool` method becomes a tool that operators can call and macros can replay:

```python
from mobilerun.core.extensions import Extension, tool

class Orders(Extension):
    default_name = "orders"

    @tool
    async def status(self, order_id: str) -> str:
        """Return the shipping status of an order."""
        return "shipped"
```

See [extensions](mobilerun/core/extensions/README.md#build-and-record-an-extension).

### Write an operator

An operator decides how a task runs on a phone. Implement `_execute`; callers use `await TapOperator().do(phone, "tap")`:

```python
from mobilerun.core.operator import Operator
from mobilerun.models.results import ExecutionResult

class TapOperator(Operator):
    async def _execute(self, device, instruction, *, output=None, max_steps=None, timeout=None):
        await device.tap(10, 20)
        return ExecutionResult(success=True, answer=instruction, device=type(device).__name__)
```

See [operators](mobilerun/core/operator/README.md#build-your-own-operator).

### Ship a CLI command

Register a [Click](https://click.palletsprojects.com) command as an entry point in the plugin’s `pyproject.toml`:

```toml
[project.entry-points."mobilerun.cli"]
hello = "example_plugin.cli:hello"
```

```python
# example_plugin/cli.py
import click

PLUGIN_API_VERSION = 1

@click.command()
def hello():
    click.echo("Hello from a plugin")
```

`mobilerun hello` now prints the greeting. See [plugins](mobilerun/addons/README.md#write-a-plugin).

## Settings

Settings are environment variables. Set them in the shell or in CI:

| Variable | Effect | Default |
| --- | --- | --- |
| `MOBILERUN_API_KEY` | Cloud API key for Python and CI. | Saved login |
| `MOBILERUN_LOG_LEVEL` | `quiet`, `normal`, `verbose`, or `debug`. | `normal` |
| `MOBILERUN_USER_CONFIG_DIR` | Folder for config, credentials, recordings, and macros. | User config folder |
| `MOBILERUN_CONFIG` | Path to another `config.yaml`. | `config.yaml` in the config folder |
| `MOBILERUN_RUNS_DIR` | Where recordings are saved. | `runs` in the config folder |
| `MOBILERUN_MACRO_DIRECTORY` | Where macros are saved. | `macros` in the config folder |
| `MOBILERUN_MACRO_DELAY` | Seconds between replayed macro actions. | `1.0` |
| `MOBILERUN_CREDENTIALS_FILE` | Local credentials file. | `credentials.yaml` in the config folder |
| `MOBILERUN_CLOUD_TASK_TIMEOUT_SECONDS` | How long to wait for a cloud task. | `1800` |

To skip the `DEVICE` argument, save a default device:

```bash
mobilerun device set-default DEVICE
```

The framework itself sends no telemetry events. See [config](mobilerun/config/README.md), [macro settings](mobilerun/macro/README.md), and [telemetry](mobilerun/telemetry/README.md).

## FAQ

- **Is a physical phone required?** No. Start with a [local Android emulator](#local-phone) or a [cloud phone for AI agents](#cloud-phone-for-ai-agents).
- **Does computer use for Android and iOS work the same way?** Both platforms use the same device interface, but supported actions vary. For a real iPhone, [connect an existing device](#connect-your-own-phone) or choose dedicated cloud hardware.
- **How can a chat assistant act as a computer use agent for Android and iOS?** [Connect it over MCP](#mcp-server-for-android-and-ios) to let an LLM control an Android phone or iPhone from a prompt.
- **Where does the agent run?** The [agent add-on](#agent-tasks) runs locally; hosted tasks run in Mobilerun Cloud and need a cloud account.
- **Is it free?** The framework is [MIT-licensed](#license). Local device scripts need no model or cloud key. Cloud phones and hosted tasks use included credits first, then prepaid credits and permitted paid overage.

## Documentation

| Guides | Reference |
| --- | --- |
| [Framework quickstart](https://docs.mobilerun.ai/framework/quickstart) | [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference) |
| [Cloud quickstart](https://docs.mobilerun.ai/quickstart) | [CLI guide](mobilerun/cli/README.md) |
| [Device setup](https://docs.mobilerun.ai/framework/guides/device-setup) | [Package map](mobilerun/README.md) · [Changelog](CHANGELOG.md) |

## Feedback and community

Feedback is very welcome: which phone workflows worked, and what got in the way. Report bugs or suggest features in [GitHub Issues](https://github.com/droidrun/mobilerun/issues), or join the conversation on [Discord](https://discord.gg/ZZbKEZZkwK), [Telegram](https://t.me/+_r43WkbbyiA1OGUy), or [X](https://x.com/mobilerun_ai).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests, and security checks (`bandit -r mobilerun`, `safety scan`).

## License

Mobilerun is licensed under the [MIT License](LICENSE).
