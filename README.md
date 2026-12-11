<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/static-images/mobilerun-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./assets/static-images/mobilerun.png">
  <img src="./assets/static-images/mobilerun.png" width="560" alt="Mobilerun">
</picture>

<h3>Computer use for Android and iOS: give an AI agent a phone.</h3>

Formerly Droidrun.

<p>
  An open-source mobile automation framework for Android and iOS.<br>
  Script workflows in Python, test apps and sign-up/OTP flows, run benchmarks, or give an AI agent a goal.<br>
  Scale from one local phone to cloud phone fleets, using Python, the CLI, or MCP.
</p>

[![GitHub stars](https://img.shields.io/github/stars/droidrun/mobilerun?style=social)](https://github.com/droidrun/mobilerun/stargazers)
[![mobilerun.ai](https://img.shields.io/badge/mobilerun.ai-white)](https://mobilerun.ai)
[![Twitter Follow](https://img.shields.io/twitter/follow/mobilerun_ai?style=social)](https://x.com/mobilerun_ai)
[![Discord](https://img.shields.io/discord/1360219330318696488?color=white&label=Discord&logo=discord&logoColor=white)](https://discord.gg/ZZbKEZZkwK)
[![Telegram Support](https://img.shields.io/badge/Telegram-Support-26A5E4?logo=telegram&logoColor=white)](https://t.me/+_r43WkbbyiA1OGUy)
[![AndroidWorld](https://img.shields.io/badge/AndroidWorld-100%25-white)](https://mobilerun.ai/benchmark)
[![iOSWorld](https://img.shields.io/badge/iOSWorld-98.3%25-white)](https://mobilerun.ai/benchmark)

[Install](#install) · [Connect a phone](#connect-a-phone) · [MCP](#mcp-server-for-android-and-ios) · [Features](#features) · [Examples](#examples) · [Compare](#mobilerun-vs-appium-and-maestro) · [Extend](#extend-mobilerun) · [Documentation](https://docs.mobilerun.ai)

<img src="./assets/static-images/mobilerun-demo.gif" alt="An AI phone agent following a natural-language instruction on a phone screen" width="320">

</div>

## What does a phone use agent do?
Mobilerun controls Android phones, iPhones, and emulators locally or in the cloud. An AI agent can navigate apps from a plain-language goal; you can also script actions or replay a macro without an LLM. Use it for mobile app testing, E2E workflows, benchmarks, and data collection.

In our evaluation, coding agents using [mobile-harness](https://github.com/droidrun/mobile-harness) scored 100% on AndroidWorld (116/116 tasks) and averaged 98.3% on iOSWorld (133 tasks). [Trajectories and methodology](https://mobilerun.ai/benchmark/method/).

## Install
```bash
pip install mobilerun
```

Requires Python 3.11–3.13. In a uv project: `uv add mobilerun`.

To run a local AI agent on your phone, install the [`mobilerun-agents` add-on](#agent-tasks). It provides `mobilerun agent run`, formerly `mobilerun run`.

## Connect a phone
For local Android automation, connect a phone or start an Android emulator. For iPhone automation, connect an iPhone over USB or use a cloud device. The later examples use a cloud phone.

### Local phone
Install the [Android SDK and ADB prerequisites](https://docs.mobilerun.ai/framework/guides/device-setup), then start an Android emulator. Run `mobilerun device list` and substitute its serial for `emulator-5554` below. Run `mobilerun device setup emulator-5554` once to install Portal for screen labels. With the Settings icon visible:

```python
from mobilerun_core import Mobilerun

with Mobilerun() as run:
    phone = run.connect("emulator-5554")
    phone.tap_text("Settings")
```

## MCP server for Android and iOS
Give Claude access to a phone through the hosted MCP server. This command configures Claude Code and prints the sign-in step:

```bash
mobilerun mcp install --agent claude-code
```

May incur charges; see [Pricing](#pricing).

Then ask the agent: *“Open Settings on the phone and turn on dark mode.”*

| Client | Setup |
| --- | --- |
| Claude Code | `mobilerun mcp install --agent claude-code` |
| Codex | To let Codex control an Android phone or iPhone, run `mobilerun mcp install --agent codex`, then `codex mcp login mobilerun`. The ChatGPT plugin also works in Codex. |
| Cursor | `mobilerun mcp install --agent cursor`, or the [Mobilerun plugin](https://cursor.directory/plugins/mobilerun) in Cursor Directory |
| OpenCode | `mobilerun mcp install --agent opencode` |
| ChatGPT | [Give ChatGPT access to a phone](https://chatgpt.com/plugins/plugin_asdk_app_6af1abbe3dcc81919b76acb7300887db) with the Mobilerun plugin. |

Add `--project` to install for one project only. The MCP server runs phones in [Mobilerun Cloud](https://cloud.mobilerun.ai). See [MCP setup](mobilerun/mcp/README.md).

### Agent skills for mobile use
Install the agent skills for Mobilerun in Claude Code, Codex, OpenCode, or Cursor:

```bash
mobilerun skills install --all --agent claude-code
```

For mobile use straight from an editor, see the [mobile harness](https://github.com/droidrun/mobile-harness). More in [skills](mobilerun/skills/README.md).

## Connect your own phone
**Android over USB.** Enable USB debugging, plug in the phone, and accept the debugging prompt. Run `mobilerun device list` to find its serial. Replace `SERIAL` with that value; for screen labels, run `mobilerun device setup SERIAL` once.

```python
from mobilerun_core import Mobilerun

with Mobilerun() as run:
    phone = run.connect("SERIAL")
```

**Android over Wi-Fi or Portal HTTP.** See the [device setup guide](https://docs.mobilerun.ai/framework/guides/device-setup) for pairing and connection options.

**iPhone over iOS Portal.** Connect the iPhone by USB and start [mobilerun-ios](https://github.com/droidrun/mobilerun-ios-releases) with `mobilerun-ios --local UDID`. Connect to the local endpoint below. For an iOS Simulator running Portal, use port `6643` instead.

```python
from mobilerun_core import Mobilerun

with Mobilerun() as run:
    phone = run.connect(url="http://localhost:8080", platform="ios")
```

### Cloud phone for AI agents
Start with one cloud phone for AI agents, then add phones as needed without maintaining a device farm.

Sign in, create a proxy, and create a cloud phone:

May incur charges; see [Pricing](#pricing).

```bash
mobilerun account login
mobilerun proxy create --country US --type residential  # prints PROXY_ID
mobilerun device cloud create --name demo --plan minute --proxy PROXY_ID  # prints DEVICE_ID
```

An existing Connect proxy ID can be reused instead of creating one; `mobilerun proxy list` shows available proxies. Cloud phone creation requires a Connect proxy ID, not a custom proxy URL.

Run `create` again for every extra phone to build a fleet of devices.


Set [`MOBILERUN_API_KEY`](https://docs.mobilerun.ai/api-keys), then connect by ID. Available actions depend on the phone and backend:

```python
from mobilerun_core import Mobilerun

with Mobilerun() as run:
    phone = run.connect("DEVICE_ID")
    phone.tap_text("Settings")
```

The CLI takes the same ID: `mobilerun device input tap 100 200 DEVICE_ID`.

| Goal | Command |
| --- | --- |
| Stop Cloud Android and keep its data | `mobilerun device cloud stop DEVICE_ID` |
| Delete the phone and its data | `mobilerun device cloud terminate DEVICE_ID` |

More in the [cloud devices guide](https://docs.mobilerun.ai/devices).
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
| [Phone numbers](mobilerun/core/phone_number/README.md) | Receive SMS verification codes. |
| [Mailboxes](mobilerun/core/mailbox/README.md) | Receive email verification codes. |
| [Proxies](mobilerun/core/proxy/README.md) | Give a cloud phone an IP address and country; see also [Cloud docs](https://docs.mobilerun.ai/proxies). |
| [Webhooks](mobilerun/core/webhooks/README.md) | Send task results to a backend. |
| [Workspace](mobilerun/core/WORKSPACE.md) | Keep apps and files ready for cloud phones. |
| [Credential vault](mobilerun/core/credentials/README.md) | Give hosted agents vault references rather than passwords. |

### Control
Open Android Settings and capture the screen on a connected phone:

```python
from mobilerun_core import Mobilerun

with Mobilerun() as run:
    phone = run.connect("DEVICE_ID")
    phone.start_app("com.android.settings")
    image = phone.screenshot()
```

The CLI also supports actions, for example `mobilerun device input type "hello" DEVICE`.

`tap_text` finds an element by its visible label, so scripts keep working across screen sizes. Full list in the [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference) and the [CLI guide](mobilerun/cli/README.md).

### Recordings
> [!NOTE]
> This example uses top-level `await`; run it in a notebook or with `python -m asyncio`.

Record device actions once to build a reusable [macro](#macros). The recorder captures actions made through the connected `phone` handle:

```python
from mobilerun_core import AsyncMobilerun
from mobilerun.core.runs import ScreenRecording

async with AsyncMobilerun() as run:
    phone = await run.connect("DEVICE")
    async with ScreenRecording(phone) as recorded:
        await phone.start_app("com.android.settings")  # Android
        recorded.finish("succeeded")
    print(recorded.run_dir)
```

`ScreenRecording` stores each action with the screen before and after it. `ActionRecording` stores the actions only. See [runs](mobilerun/core/runs/README.md).

### Macros
Build the macro in the same session as the recording, or replace `recorded.run_dir` with the printed run directory as a `pathlib.Path`:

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
Store a login in a [private credentials file](mobilerun/core/credentials/README.md) or environment variables. `FileCredentials` can type a secret by name using Android Portal. Hosted agents use cloud vault references, not local values.

### Masking
Masking is opt-in: pass credentials to a screen view or recording and set `mask=True`. It hides saved secrets and password fields, subject to [limits](mobilerun/core/credentials/README.md#limits); `phone.screenshot()` is always raw.

### Agent tasks
#### Local agent
Local LLM agents live in the `mobilerun-agents` add-on (`pip install mobilerun-agents`). It provides `mobilerun agent run "goal"`, formerly `mobilerun run`.

#### Hosted agent
Let an AI agent control an Android phone or iPhone by describing the outcome. The hosted agent works through the screens:

May incur charges; see [Pricing](#pricing).

```bash
mobilerun task run "Open Settings and turn on dark mode" --device DEVICE_ID
mobilerun task list --status running --json
mobilerun task trajectory TASK_ID
```

`task trajectory` shows the agent's steps. See [operators](mobilerun/core/operator/README.md) for Python usage and [task model selection](https://docs.mobilerun.ai/agent#model-selection).

## Examples
Examples use an existing cloud phone unless stated otherwise.

### Mobile QA with a cloud agent
For mobile app testing on a real device, ask an Android agent to sign in and add a T-shirt to the cart; inspect the trajectory to review the result.

May incur charges; see [Pricing](#pricing).

```bash
mobilerun workspace apps upload app.apk  # prints the workspace App ID
mobilerun device app install --app-id APP_ID --device DEVICE_ID
mobilerun task run "Open Shop, sign in, add a T-shirt to the cart" --device DEVICE_ID
mobilerun task trajectory TASK_ID
mobilerun workspace apps remove APP_ID  # remove only the app uploaded above
```

### Mobile scraping: check prices by country
Collect data from apps without an API: ask an agent for a price in the German storefront.

May incur charges; see [Pricing](#pricing).

```bash
mobilerun proxy create --country DE --type residential
mobilerun device cloud create --country DE --plan minute --proxy PROXY_ID
mobilerun task run "Find the price of a T-shirt on Amazon Germany" --device DEVICE_ID
mobilerun task trajectory TASK_ID
mobilerun device cloud terminate DEVICE_ID
mobilerun proxy release PROXY_ID
```

### Test your app's SMS sign-up flow
Test the Shop app’s sign-up flow with a disposable test account. Receive an SMS code and enter it on the phone; the number need not be attached to the phone. Substitute the printed phone number and its ID in the commands below. `included_only` fails rather than offering a paid rental.

May incur charges; see [Pricing](#pricing).

```bash
mobilerun number create --country US --plan included_only
```

Start the code listener in a second terminal **before** running the sign-up task:

```bash
mobilerun number code NUMBER_ID --timeout 300
```

Back in the first terminal, run sign-up with the printed phone number in place of `+1...`, then enter the code printed in the second terminal:

May incur charges; see [Pricing](#pricing).

```bash
mobilerun task run "Sign up in the Shop app with +1... and stop at the code screen" --device DEVICE_ID
mobilerun task run "Enter the code CODE" --device DEVICE_ID
mobilerun number release NUMBER_ID
```

Release only the number created for this example.

### What agents do with a prompt
Select a video for the full walkthrough.

[![A mobile use agent looking for accommodation on a phone](assets/static-images/demo-apartment-search.gif)](https://youtu.be/VUpCyq1PSXw)

[![Mobilerun finding trending content](assets/static-images/demo-reddit-trends.gif)](https://youtu.be/7V8S2f8PnkQ)

[![Mobilerun generating business leads with Google Maps on a cloud device](assets/static-images/google-maps.gif)](https://www.youtube.com/watch?v=CaL71WorysA)

## Extend Mobilerun
Mobilerun is built from small parts that can be replaced or extended.

Build [extensions](mobilerun/core/extensions/README.md#build-and-record-an-extension) to add tools, write an [operator](mobilerun/core/operator/README.md#build-your-own-operator) to control task execution, or register a [CLI plugin](mobilerun/addons/README.md#write-a-plugin).

## Mobilerun vs Appium and Maestro
These tools can complement each other in a mobile testing workflow.

| | Mobilerun | Appium | Maestro |
| --- | --- | --- | --- |
| Interface | Python, CLI, MCP | WebDriver clients in multiple languages | YAML flows via CLI |
| Automation | Scripts and plain-language agent tasks | Selector-based scripts in multiple languages | Declarative mobile UI flows |
| Devices | Local and cloud phones, Android emulators, iOS simulators | Local and remote devices, emulators, simulators | Local and cloud devices, emulators, simulators |

## Settings
Settings are environment variables. Set them in the shell or in CI:

| Variable | Effect | Default |
| --- | --- | --- |
| `MOBILERUN_API_KEY` | Cloud API key for Python and CI. | Saved login |
| `MOBILERUN_LOG_LEVEL` | `quiet`, `normal`, `verbose`, or `debug`. | `normal` |
| `MOBILERUN_USER_CONFIG_DIR` | Folder for config, credentials, recordings, and macros. | User config folder |
| `MOBILERUN_CONFIG` | Path to another `config.yaml`. | `config.yaml` in the config folder |

The framework itself sends no telemetry events. See [config](mobilerun/config/README.md), [macro settings](mobilerun/macro/README.md), and [telemetry](mobilerun/telemetry/README.md).

## FAQ
- **Is a physical phone required?** No. Start with a [local Android emulator](#local-phone) or a [cloud phone for AI agents](#cloud-phone-for-ai-agents).
- **Does computer use for Android and iOS work the same way?** Both platforms use the same device interface, but supported actions vary. For a real iPhone, [connect an existing device](#connect-your-own-phone) or choose dedicated cloud hardware.
- **How can a chat assistant act as a computer use agent for Android and iOS?** [Connect it over MCP](#mcp-server-for-android-and-ios) to let an LLM control an Android phone or iPhone from a prompt.
- **Where does the agent run?** The [agent add-on](#agent-tasks) runs locally; hosted tasks run in Mobilerun Cloud and need a cloud account.
- **Can I use Claude Code, Codex, or Cursor?** Yes. See [MCP setup](#mcp-server-for-android-and-ios).
- **Is it an Appium alternative?** It can be, depending on your workflow. See [the comparison](#mobilerun-vs-appium-and-maestro).
- **Is it free?** The framework is [MIT-licensed](#license). Local scripts need no model or cloud key. See [Pricing](#pricing).

## Pricing
Local device scripts need no cloud account. Device minutes, AI credits, and residential proxy traffic use included allowances first, then prepaid credits and permitted paid overage. Local agents may incur model-provider charges. See [credits](https://docs.mobilerun.ai/credits).

Number or mailbox creation outside the included quota needs payment. In Python, `checkout="browser"` opens checkout and waits; the default raises `PaymentRequired`. Release only resources you created, not borrowed numbers, mailboxes, or proxies.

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
