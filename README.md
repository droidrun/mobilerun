<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/static-images/mobilerun-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./assets/static-images/mobilerun.png">
  <img src="./assets/static-images/mobilerun.png" width="560" alt="Mobilerun">
</picture>

<h3>Computer use for Android and iOS: give an AI agent a phone.</h3>

<p>
  An open source mobile agent framework for local and cloud phones.<br>
  Give an agent a goal, script each tap in Python, or control a phone from chat.
</p>

[![GitHub stars](https://img.shields.io/github/stars/droidrun/mobilerun?style=social)](https://github.com/droidrun/mobilerun/stargazers)
[![mobilerun.ai](https://img.shields.io/badge/mobilerun.ai-white)](https://mobilerun.ai)
[![Twitter Follow](https://img.shields.io/twitter/follow/usematix?style=social)](https://x.com/usematix)
[![Discord](https://img.shields.io/discord/1360219330318696488?color=white&label=Discord&logo=discord&logoColor=white)](https://discord.gg/ZZbKEZZkwK)
[![Telegram Support](https://img.shields.io/badge/Telegram-Support-26A5E4?logo=telegram&logoColor=white)](https://t.me/+_r43WkbbyiA1OGUy)
[![Benchmark](https://img.shields.io/badge/Benchmark-91.4﹪-white)](https://mobilerun.ai/blog/posts/achieving-914-on-android-world-a-new-approach-to-mobile-ui-automation)

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun) |
[Español](https://zdoc.app/es/droidrun/mobilerun) |
[Français](https://zdoc.app/fr/droidrun/mobilerun) |
[日本語](https://zdoc.app/ja/droidrun/mobilerun) |
[한국어](https://zdoc.app/ko/droidrun/mobilerun) |
[Português](https://zdoc.app/pt/droidrun/mobilerun) |
[Русский](https://zdoc.app/ru/droidrun/mobilerun) |
[中文](https://zdoc.app/zh/droidrun/mobilerun)

[News](#news) · [Install](#install) · [Connect a phone](#connect-a-phone) · [Run an agent](#agent-tasks) · [MCP](#mcp-server-for-android-and-ios) · [Examples](#examples) · [Features](#features) · [Docs](https://docs.mobilerun.ai)

<img src="./assets/static-images/mobilerun-demo.gif" alt="An AI phone agent following a natural-language instruction on a phone screen" width="320">

</div>

## News

- **Dec 30, 2026** · [Agents 0.2.4](https://github.com/droidrun/mobilerun-agents/releases/tag/v0.2.4) calls tools more reliably. [Agents 0.2.3](https://github.com/droidrun/mobilerun-agents/releases/tag/v0.2.3) lets you solve a CAPTCHA while the agent waits, then continues the same run.
- **Dec 29, 2026** · [Framework 2.0](https://github.com/droidrun/mobilerun/releases/tag/v2.0.0) lets you run any installed operator from Python or the terminal.
- **Dec 11, 2026** · [Framework 1.0](https://github.com/droidrun/mobilerun/releases/tag/v1.0.0) introduced one typed device API for local and cloud phones.
- **Nov 3, 2026** · [Mobile Harness](https://github.com/droidrun/mobile-harness), our skills for coding agents, scores [100% on AndroidWorld and 98.34% on iOSWorld](https://mobilerun.ai/benchmark/) (mean scores).

[Older releases](https://github.com/droidrun/mobilerun/releases)

## What does a phone use agent do?

Tell an AI phone agent: *“Add a T-shirt to the cart and check that it shows one item.”*
It opens the app, reads the screen and decides what to tap or type next.

You can also use Mobilerun as a phone framework without an LLM. Control Android
and iPhone apps directly, or record a successful run and [replay it](#macros)
for mobile testing. Both platforms share an interface. Supported actions vary
by device and backend.

## Install

Use Python 3.11–3.13. In a uv project, use `uv add mobilerun`.

```bash
pip install mobilerun
```

Upgrading from 1.0? Framework 2.0 requires Core 3. [Check your add-ons and pins](mobilerun/core/PHONES.md#upgrading-from-10).

## Connect a phone

### Cloud phone for AI agents

**Recommended:** no ADB, USB or Portal setup. Use an existing Android phone
or a dedicated iPhone in [Mobilerun Cloud](https://cloud.mobilerun.ai), or create a phone below.

Set [`MOBILERUN_API_KEY`](https://docs.mobilerun.ai/api-keys) in your environment.
The CLI and framework clients also accept [`mobilerun account login`](mobilerun/cli/auth/README.md), but Core
collections such as `Devices()` do **not** read that saved login.

```bash
mobilerun device list --cloud
```

**Costs:** Cloud phone time, residential proxy traffic, storage and hosted AI
tasks use included allowances first, then prepaid balances and permitted paid
overage. Number and mailbox rentals require checkout. Local agent runs can
incur model provider charges. Local device scripts need no model or cloud key.

**Already have a phone?** Skip creation. Otherwise, use a key with purchase
permissions. Reuse a Connect proxy ID from `mobilerun proxy list` if you have one.
Cloud creation requires a Connect proxy ID, not a custom proxy URL.

```bash
mobilerun proxy create --country US --type residential  # Buys a proxy. Copy PROXY_ID.
mobilerun device cloud create --name demo --plan minute --proxy PROXY_ID  # Metered phone. Copy DEVICE_ID.
```

With the Settings icon visible, replace `DEVICE_ID` and run:

```python
from mobilerun_core import BlockingDevice, Devices

phone = BlockingDevice.get(Devices(), "DEVICE_ID")
phone.tap_text("Settings")
phone.close()
```

**Closing the connection does not stop the phone.** When finished, stop a
metered Cloud Android phone with `mobilerun device cloud stop DEVICE_ID` to
keep its data. To delete a temporary phone and its data, use
`mobilerun device cloud terminate DEVICE_ID`. Only then release an unused proxy
you bought for it with `mobilerun proxy release PROXY_ID`. Never release a reused proxy.

[Cloud devices guide](https://docs.mobilerun.ai/cloud-devices) · [Control several phones](mobilerun/core/PHONES.md#several-cloud-phones)

### Local phone

Start an Android emulator or enable USB debugging on your phone, plug it in
and accept the prompt. With ADB on your `PATH`, find the serial (for example,
`emulator-5554`) and install Portal once for screen labels:

```bash
mobilerun device list
mobilerun device setup SERIAL
```

Replace `SERIAL` with that value. With Settings visible:

```python
from mobilerun_core import BlockingDevice, LocalDevices

phone = BlockingDevice.get(LocalDevices(), "SERIAL")
phone.tap_text("Settings")
phone.close()
```

For an [iPhone over USB](mobilerun/core/PHONES.md#iphone-over-usb), run `mobilerun-ios --local UDID`.
See also [Android over Wi-Fi](mobilerun/core/PHONES.md#android-over-wi-fi),
[Portal HTTP](mobilerun/core/PHONES.md#android-over-portal-http) and [async connections](mobilerun/core/PHONES.md#async-connections).

## Agent tasks

### Local agent

Run the agent on your computer. A local phone needs no Mobilerun Cloud account.
Install the default agent, add your provider key when prompted and choose a
model you can access. This example uses OpenAI:

```bash
pip install mobilerun-agents
mobilerun agent providers add openai
mobilerun agent profiles add luna --provider openai --model gpt-6-luna
mobilerun agent configure fast --selector luna
mobilerun agent configure default fast
```

The agent can send screen contents to the model and act without confirmation
for each tap. Check `mobilerun agent run --help` for masking options before
using sensitive data. Use `--no-record` to disable recording. The add-on also
sends usage events that include the task text; set `DO_NOT_TRACK=1` to
[opt out](mobilerun/telemetry/README.md#opting-out).

```bash
mobilerun agent run "Open Settings and read the Android version" --cloud -d DEVICE_ID --steps 10
```

For local Android, replace `--cloud -d DEVICE_ID` with `--android -d SERIAL`.
Or run it from Python, in a notebook or `python -m asyncio`:

```python
from mobilerun_agents import MobilerunAgent
from mobilerun_core import Devices

devices = Devices()
phone = await devices.get("DEVICE_ID")

agent = MobilerunAgent()
task = await agent.run(device=phone, task="Open Settings and read the Android version", max_steps=10)
result = await task.wait()
print(result.message)

await phone.aclose()
await devices.aclose()
```

For a local phone, import `LocalDevices`, use `phone = await LocalDevices().get("SERIAL")` and drop the `devices` lines.

- **Limit steps:** use `--steps 10` or `max_steps=10`.
- **Limit phone actions:** `tools=[phone.tap, phone.type]` allows only those two. Functions and resources alone leave all standard actions enabled.
- **Stop:** press Ctrl-C or call `await task.stop()`. If `task.wait()` times out, the agent keeps running until you stop it.

[Agent controls and custom tools](mobilerun/core/operator/README.md#limit-and-stop-a-local-agent) · [Try a task offline](tests/demos/LOCAL_TASKS.md) · [Other operators](mobilerun/addons/README.md#add-options-to-an-installed-operator)

### Hosted agent

Run a goal on a cloud phone without installing the add-on. Use the returned
task ID to inspect each step:

```bash
mobilerun task run "Open Settings and turn on dark mode" --device DEVICE_ID
mobilerun task trajectory TASK_ID
```

[Choose a model or schedule a task](mobilerun/core/operator/README.md#cloud-operator) · [List and stop tasks](mobilerun/cli/README.md#cloud-tasks)

## MCP server for Android and iOS

Give Claude Code access to a cloud phone. Follow the printed sign-in step,
then ask: *“Open Settings on the phone and turn on dark mode.”*

```bash
mobilerun mcp install --agent claude-code
```

Add `--project` for one project only. For Codex, Cursor or OpenCode, replace
`claude-code` with `codex`, `cursor` or `opencode`. For Codex, then run
`codex mcp login mobilerun`. The [ChatGPT plugin](https://chatgpt.com/plugins/plugin_asdk_app_6af1abbe3dcc81919b76acb7300887db)
also works in Codex. Cursor users can install the [Cursor plugin](https://cursor.directory/plugins/mobilerun).

Phones run in [Mobilerun Cloud](https://cloud.mobilerun.ai). Phone and AI usage
uses included credits first, then prepaid credits and permitted paid overage.
See [MCP setup](mobilerun/mcp/README.md).

For mobile use in Claude Code, Codex, OpenCode or Cursor, install [agent skills](mobilerun/skills/README.md)
with `mobilerun skills install --all --agent claude-code` or try the
[mobile harness](https://github.com/droidrun/mobile-harness).

## Examples

- [Cloud quickstart](#cloud-phone-for-ai-agents): create a phone, then [record and replay](#macros) your first action.
- [Mobile QA](mobilerun/core/EXAMPLES.md#mobile-qa-with-a-cloud-agent): install an APK and check the cart count after adding an item.
- [Mobile scraping](mobilerun/core/EXAMPLES.md#mobile-scraping-check-prices-by-country): read a regional price from an app without an API and return structured data.
- [Sign-up](mobilerun/core/EXAMPLES.md#sign-up-with-a-fresh-phone-number): start listening for an SMS before the app sends it.
- [Video demos](mobilerun/core/EXAMPLES.md#what-agents-do-with-a-prompt): find accommodation, trending posts or leads on Google Maps.

### Macros

Record an Android action on a [cloud phone](#cloud-phone-for-ai-agents), then
turn it into a macro. Run this in a notebook or `python -m asyncio`:

```python
from mobilerun_core import Devices
from mobilerun.core.runs import ScreenRecording
from mobilerun.macro import build_macro

async with Devices() as devices, await devices.get("DEVICE_ID") as phone:
    async with ScreenRecording(phone) as recorded:
        await phone.start_app("com.android.settings")
        recorded.finish("succeeded")
    print(recorded.run_dir)
    build_macro(recorded.run_dir / "steps.jsonl", "open-settings")
```

Review actions and screenshots before replaying or sharing. Return the phone
to the starting screen, then replay without an LLM or tokens:

```bash
mobilerun macro replay open-settings DEVICE_ID
```

### Credentials

Save a cloud login with `mobilerun credentials save com.example.shop login`.
[Give a hosted agent a vault reference](mobilerun/core/credentials/README.md#hosted-tasks),
not the password. For [local typing](mobilerun/core/credentials/README.md#local-files-and-replay),
keep credential files private (`chmod 600` on POSIX).

Screens and recordings are raw by default. Enable masking separately for each.
Direct screenshots stay raw. [Check masking limits](mobilerun/core/credentials/README.md#limits).

## Features

| To… | Start here |
| --- | --- |
| Tap, type, scroll, open apps or take screenshots | [Phone control](mobilerun/core/PHONES.md) · [CLI](mobilerun/cli/README.md) |
| Give a chat assistant a phone | [MCP setup](mobilerun/mcp/README.md) · [Skills](mobilerun/skills/README.md) |
| Run a goal or check a result | [Operators](mobilerun/core/operator/README.md) · [Local tasks](tests/demos/LOCAL_TASKS.md) |
| Capture actions with or without before-and-after screens | [Recordings](mobilerun/core/runs/README.md) · [Macro replay](mobilerun/macro/README.md) |
| Prepare a screen for a model or mask held secrets | [Screen views](mobilerun/core/screen/README.md) · [Credentials](mobilerun/core/credentials/README.md) |
| Receive verification codes | [Phone numbers](mobilerun/core/phone_number/README.md) · [Mailboxes](mobilerun/core/extensions/README.md#mailboxes) |
| Give each phone a regional IP address | [Proxies](mobilerun/core/proxy/README.md#choose-a-proxy) |
| Share apps and files across phones | [Workspace](mobilerun/core/WORKSPACE.md) |
| Send signed results to your backend | [Webhooks](mobilerun/core/webhooks/README.md) |
| Run a typed Python script in a routine | [Functions](mobilerun/addons/README.md#functions) |
| Extend Mobilerun | [Add a tool](mobilerun/core/extensions/README.md#build-and-record-an-extension) · [Write an operator](mobilerun/core/operator/README.md#build-your-own-operator) · [Ship a CLI plugin](mobilerun/addons/README.md#write-a-plugin) |

## Settings

Set [environment variables](mobilerun/config/README.md#settings-overview) in
your shell or CI. Use `mobilerun device set-default DEVICE` to omit the device
argument. See [macro settings](mobilerun/macro/README.md) for replay options.

After a successful device command, the CLI reports the platform and backend
at most once per installation per UTC day. Set `DO_NOT_TRACK=1` to
[opt out](mobilerun/telemetry/README.md).

## Documentation

[Framework quickstart](https://docs.mobilerun.ai/framework/quickstart) · [Cloud quickstart](https://docs.mobilerun.ai/quickstart) · [Device setup](https://docs.mobilerun.ai/framework/guides/device-setup) · [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference) · [Package map](mobilerun/README.md) · [Changelog](CHANGELOG.md)

## Feedback and community

Tell us which workflow worked and where you got stuck. [Report a bug or suggest a feature](https://github.com/droidrun/mobilerun/issues), or join us on [Discord](https://discord.gg/ZZbKEZZkwK), [Telegram](https://t.me/+_r43WkbbyiA1OGUy) or [X](https://x.com/usematix).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and security checks (`bandit -r mobilerun`, `safety scan`).

## License

Mobilerun is licensed under the [MIT License](LICENSE).
