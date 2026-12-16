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

[MCP](#mcp-server-for-android-and-ios) · [Connect a phone](#connect-a-phone) · [Features](#features) · [Examples](#examples-and-demos) · [Documentation](#documentation)

<img src="./assets/static-images/mobilerun-demo.gif" alt="An AI phone agent following a natural-language instruction on a phone screen" width="320">

</div>

## What does a phone use agent do?

Mobilerun brings computer use for Android and iOS to local and cloud phones. Give a phone use agent a goal in plain language to test an app or collect data. For repeatable workflows without an LLM, script device actions directly or replay a recorded macro.

## Install

```bash
pip install mobilerun
```

Requires Python 3.11–3.13. In a uv project, run `uv add mobilerun`.

The local agent add-on, `mobilerun-agents`, is not yet publicly available. For hosted agents, see [agent tasks](mobilerun/core/operator/README.md#running-agent-tasks).

## MCP server for Android and iOS

Give Claude access to a phone through the hosted MCP server:

```bash
mobilerun mcp install --agent claude-code
```

Then ask: *“Open Settings on the phone and turn on dark mode.”*

| Client | Setup |
| --- | --- |
| Claude Code | `mobilerun mcp install --agent claude-code` |
| Codex | `mobilerun mcp install --agent codex`, then `codex mcp login mobilerun`; the ChatGPT plugin also works in Codex. |
| Cursor | `mobilerun mcp install --agent cursor`, or the [Cursor plugin](https://cursor.directory/plugins/mobilerun) |
| OpenCode | `mobilerun mcp install --agent opencode` |
| ChatGPT | Install the [Mobilerun plugin](https://chatgpt.com/plugins/plugin_asdk_app_6af1abbe3dcc81919b76acb7300887db). |

Add `--project` for project-only installation. The server uses [Mobilerun Cloud](https://cloud.mobilerun.ai); phone and AI usage may incur charges after included credits. See [MCP client setup](mobilerun/mcp/README.md#client-setup).

### Agent skills for mobile use

Install skills for Claude Code, Codex, OpenCode, or Cursor:

```bash
mobilerun skills install --all --agent claude-code
```

See the [skills guide](mobilerun/skills/README.md) and [mobile harness](https://github.com/droidrun/mobile-harness).

## Connect a phone

Start an Android emulator. On the first run, install Portal for screen labels with `mobilerun device setup emulator-5554`. With the Settings icon visible:

```python
from mobilerun_core import Mobilerun

with Mobilerun() as run:
    phone = run.connect("emulator-5554")
    phone.tap_text("Settings")
```

Connect an Android phone over USB or Wi-Fi with [device setup](mobilerun/cli/README.md#connect-a-phone). Android Portal HTTP and iOS Portal connections are also covered there.

[Create or connect a cloud phone](mobilerun/cli/README.md#cloud-phone) to run remotely. Cloud phones and proxies may incur charges. Stop or terminate phones you create and release only proxies you own; follow the linked lifecycle instructions.

## Features

Device capabilities vary by platform and backend. Cloud resources and hosted agents may incur charges.

| Feature | Guide |
| --- | --- |
| Control | Tap, type, scroll, and inspect screens: [CLI](mobilerun/cli/README.md#quick-example) · [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference). |
| Recording | Save actions and screens: [runs](mobilerun/core/runs/README.md). |
| Macros | Replay actions without an LLM: [macros](mobilerun/macro/README.md). |
| Credentials and masking | Use saved secrets and mask screen views: [credentials](mobilerun/core/credentials/README.md). Masking is opt-in and has [limits](mobilerun/core/credentials/README.md#limits). |
| Agent tasks | Run a hosted agent: [operators](mobilerun/core/operator/README.md#running-agent-tasks) · [CLI](mobilerun/cli/README.md#cloud-tasks). |
| Phone numbers | Receive verification codes: [phone numbers](mobilerun/core/phone_number/README.md). |
| Mailboxes | Receive verification codes: [mailboxes](mobilerun/core/mailbox/README.md). |
| Proxies | Choose a cloud phone's network location: [proxy choices](mobilerun/core/proxy/README.md#proxy-choices). |
| Webhooks | Send task results to an endpoint: [webhooks](mobilerun/core/webhooks/README.md) · [CLI](mobilerun/cli/README.md#webhook). |
| Workspace | Store apps and files for cloud phones: [workspace](mobilerun/core/WORKSPACE.md) · [CLI](mobilerun/cli/README.md#workspace). |
| Credential vault | Give hosted agents vault references: [credentials](mobilerun/core/credentials/README.md). |
| Extensions and plugins | Add [tools](mobilerun/core/extensions/README.md#build-and-record-an-extension), [operators](mobilerun/core/operator/README.md#build-your-own-operator), or [CLI commands](mobilerun/addons/README.md#write-a-plugin). |
| Settings | Configure devices, recordings, and tasks: [settings](mobilerun/config/README.md#settings-overview) · [saved device](mobilerun/config/README.md#saved-cli-device) · [macro settings](mobilerun/macro/README.md) · [telemetry](mobilerun/telemetry/README.md). |

The framework emits no telemetry events by itself. The separate agent add-on sends events unless opted out; see [telemetry](mobilerun/telemetry/README.md).

## Examples and demos

With a cloud account, a connected cloud phone, and an app already installed, run a hosted task:

```bash
mobilerun task run "Open Settings and turn on dark mode" --device DEVICE_ID
mobilerun task trajectory TASK_ID
```

Hosted tasks and phone time may incur charges after included allowances. Stop or terminate a phone you created when finished; do not terminate a borrowed phone. See [cloud phone lifecycle](mobilerun/cli/README.md#cloud-phone).

- [Example prerequisites](examples/README.md#prerequisites)
- [Mobile QA with a cloud agent](examples/README.md#mobile-qa-with-a-cloud-agent)
- [Mobile scraping: check prices by country](examples/README.md#mobile-scraping-check-prices-by-country)
- [Sign up with a fresh phone number](examples/README.md#sign-up-with-a-fresh-phone-number)
- [Demo videos](examples/README.md#demo-videos)

## FAQ

- **Which platforms are supported?** Android and iOS share a device interface, but supported actions vary by backend. Start with a [local emulator](#connect-a-phone), [your own phone](mobilerun/cli/README.md#connect-a-phone), or a [cloud phone](mobilerun/cli/README.md#cloud-phone).
- **Local or cloud?** Scripts can run locally. Hosted tasks and cloud phones require a cloud account; the local agent add-on is not yet publicly available.
- **Is it free?** The framework is [MIT-licensed](#license). Local scripts need no model or cloud key. Cloud phones and hosted tasks use included credits first, then prepaid credits and permitted paid overage.

## Documentation

| Guides | Reference |
| --- | --- |
| [Framework quickstart](https://docs.mobilerun.ai/framework/quickstart) | [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference) |
| [Cloud quickstart](https://docs.mobilerun.ai/quickstart) | [CLI guide](mobilerun/cli/README.md) |
| [Device setup](https://docs.mobilerun.ai/framework/guides/device-setup) | [Package map](mobilerun/README.md) · [Changelog](CHANGELOG.md) |

## Feedback and community

Report bugs or suggest features in [GitHub Issues](https://github.com/droidrun/mobilerun/issues). Join us on [Discord](https://discord.gg/ZZbKEZZkwK), [Telegram](https://t.me/+_r43WkbbyiA1OGUy), or [X](https://x.com/mobilerun_ai).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, tests, and security checks.

## License

Mobilerun is licensed under the [MIT License](LICENSE).
