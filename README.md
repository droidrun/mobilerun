<picture align="center">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/static-images/mobilerun-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./assets/static-images/mobilerun.png">
  <img src="./assets/static-images/mobilerun.png"  width="full">
</picture>

## Extend Mobilerun

- [Build an operator](mobilerun/core/operator/README.md#build-your-own-operator)
- [Build an extension](mobilerun/core/extensions/README.md#build-and-record-an-extension)
- [Build a CLI plugin](mobilerun/addons/README.md#write-a-plugin)

<p align="center">
  <strong>Mobilerun is an open-source framework for mobile app testing, QA, and running AI agents on real Android and iOS devices.</strong><br>
  It gives agents mobile-native tools to inspect UI state, understand screenshots, tap, swipe, type, plan multi-step workflows, and return results through a CLI or Python API.
</p>

<div align="center">

<a href="https://docs.mobilerun.ai">📕 Documentation</a>
·
<a href="https://cloud.mobilerun.ai">☁️ Mobilerun Cloud</a>
·
<a href="https://github.com/droidrun/mobile-harness">🛡️ Mobile Harness</a>

[![GitHub stars](https://img.shields.io/github/stars/droidrun/mobilerun?style=social)](https://github.com/droidrun/mobilerun/stargazers)
[![mobilerun.ai](https://img.shields.io/badge/mobilerun.ai-white)](https://mobilerun.ai)
[![Twitter Follow](https://img.shields.io/twitter/follow/mobilerun_ai?style=social)](https://x.com/mobilerun_ai)
[![Discord](https://img.shields.io/discord/1360219330318696488?color=white&label=Discord&logo=discord&logoColor=white)](https://discord.gg/ZZbKEZZkwK)
[![Telegram Support](https://img.shields.io/badge/Telegram-Support-26A5E4?logo=telegram&logoColor=white)](https://t.me/+_r43WkbbyiA1OGUy)
[![Benchmark](https://img.shields.io/badge/Benchmark-91.4﹪-white)](https://mobilerun.ai/benchmark)



<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://api.producthunt.com/widgets/embed-image/v1/top-post-badge.svg?post_id=983810&theme=dark&period=daily&t=1753948032207">
  <source media="(prefers-color-scheme: light)" srcset="https://api.producthunt.com/widgets/embed-image/v1/top-post-badge.svg?post_id=983810&theme=neutral&period=daily&t=1753948125523">
  <a href="https://www.producthunt.com/products/droidrun-framework-for-mobile-agent?embed=true&utm_source=badge-top-post-badge&utm_medium=badge&utm_source=badge-droidrun" target="_blank"><img src="https://api.producthunt.com/widgets/embed-image/v1/top-post-badge.svg?post_id=983810&theme=neutral&period=daily&t=1753948125523" alt="Droidrun - Give&#0032;AI&#0032;native&#0032;control&#0032;of&#0032;physical&#0032;&#0038;&#0032;virtual&#0032;phones&#0046; | Product Hunt" style="width: 200px; height: 54px;" width="200" height="54" /></a>
</picture>


[Deutsch](https://zdoc.app/de/droidrun/mobilerun) | 
[Español](https://zdoc.app/es/droidrun/mobilerun) | 
[français](https://zdoc.app/fr/droidrun/mobilerun) | 
[日本語](https://zdoc.app/ja/droidrun/mobilerun) | 
[한국어](https://zdoc.app/ko/droidrun/mobilerun) | 
[Português](https://zdoc.app/pt/droidrun/mobilerun) | 
[Русский](https://zdoc.app/ru/droidrun/mobilerun) | 
[中文](https://zdoc.app/zh/droidrun/mobilerun)

</div>


<p align="center">
  <img src="./assets/static-images/mobilerun-demo.gif" alt="Mobilerun automating a phone with natural language" width="320">
</p>

## What is Mobilerun?

Use [mobilerun-core](https://github.com/droidrun/mobilerun-core) to connect to Android and iOS devices and run native actions. This framework adds a CLI, extensions, operators, recording and macro replay. Devices can be local or hosted in [Mobilerun Cloud](https://cloud.mobilerun.ai). See the [changelog](CHANGELOG.md) for migration details.

The core backend split is in progress: cloud, local Android and local iOS use `AsyncCloudDevice`, `AsyncLocalAndroidDevice` and `AsyncLocalIOSDevice`, respectively, all subclasses of `AsyncDevice`; unknown drivers and fakes use plain `AsyncDevice`.

## Install

Requires Python 3.11–3.13.

```bash
pip install mobilerun
# Or, in a uv project:
uv add mobilerun
# Or install the CLI as a tool:
uv tool install mobilerun
```

Local AI agents require `mobilerun-agents`, a separate add-on that is not yet publicly published. There is no public pip or uv install command for the add-on. The base CLI, direct device actions and macros do not require it.

## 60-second quickstart

Connect an Android device or emulator with [ADB](https://developer.android.com/studio/releases/platform-tools) and USB debugging, then set up Portal.

If `mobilerun device list` shows no local devices on macOS, `adb` is probably not on your `PATH`. Android Studio installs it in `~/Library/Android/sdk/platform-tools`:

```bash
echo 'export PATH="$HOME/Library/Android/sdk/platform-tools:$PATH"' >> ~/.zshrc
source ~/.zshrc
mobilerun device list
```

```bash
mobilerun device setup DEVICE
mobilerun device ping DEVICE
```

Or use Python directly (replace the serial):

```python
import asyncio
from mobilerun_core import AsyncMobilerun

async def main():
    async with AsyncMobilerun() as run:
        phone = await run.connect("emulator-5554", backend="local-android-adb")
        await phone.start_app("com.android.settings")
        await phone.key("home")

asyncio.run(main())
```

## Features

- **CLI and Python:** Inspect devices, run agent tasks, and build automation workflows.
- **Android and iOS:** Drive Android with Portal, iPhones via mobilerun-ios, and iOS simulators with iOS Portal.
- **Portal control:** Inspect UI trees and screenshots; launch apps, tap, swipe and type.
- **Screens:** Use `ScreenProvider` for prompt-ready UI and optional screenshots.
- **Recording:** Capture action timings or add before/after screenshots and UI state.
- **Structured output:** Return typed results from tasks.
- **Webhooks:** [Register and test HTTPS endpoints](mobilerun/core/webhooks/README.md) for cloud events.
- **Custom tools:** Declare extension methods with `@function` and pass the extensions to an operator.
- **Docker:** The repository's [Dockerfile](Dockerfile) builds a container whose entrypoint is the Mobilerun CLI.

### Build the Docker image

Run this from the repository root every time you build the image:

```bash
git submodule update --init && git -C skills ls-files -z > SKILLS-RECORD && docker build -t mobilerun .
```

This refreshes the list of tracked skills before Docker builds the wheel without Git metadata, so submodule updates are reflected in the image.

### LLM providers

The `mobilerun-agents` add-on provides local LLM execution. Provider setup and usage charges depend on the add-on configuration.

## Easy examples

The Python snippets below use an `async def` function. Run it with `asyncio.run(...)`, as above. Device examples require a configured Portal.

### Local Android and iOS

```python
from mobilerun_core import AsyncMobilerun

async def devices(ios_portal_url: str, ios_token: str | None = None):
    async with AsyncMobilerun() as run:
        android = await run.connect("emulator-5554", backend="local-android-adb")
        await android.key("home")
        ios = await run.connect(
            backend="local-ios-http", url=ios_portal_url, token=ios_token
        )
        await ios.screenshot_bytes()
```

Use the actual iOS Portal or mobilerun-ios URL for your setup. See [device setup](https://docs.mobilerun.ai/framework/guides/device-setup).

### Cloud phone and proxy

**Cost:** creating a cloud phone and using its proxy can incur charges. Set `MOBILERUN_API_KEY`, pass an existing Connect proxy ID, and supply a [gate](https://github.com/droidrun/mobilerun-core#-hitl-gate) that approves provisioning and cleanup. This example does not buy a proxy.

```python
from mobilerun_core import AsyncMobilerun, ConnectProxyRef, HitlGate

async def cloud_phone(proxy_id: str, gate: HitlGate):
    async with AsyncMobilerun(hitl_gate=gate) as run:
        phone = await run.create_cloud(
            name="demo",
            plan="minute",
            proxy=ConnectProxyRef(proxy_id),
        )
        await phone.key("home")
```

Closing a newly created phone terminates it unless `keep=True`. Automatic termination requires the `minute` plan. Phones connected by ID are borrowed; closing them does not terminate them. Access is determined by the API key scope chosen when the key is created.

### Run an agent task

Pass the phone to a concrete operator with `await operator.do(phone, "Open Settings")` or `await operator.expect(phone, "Settings is open")`. Supply extensions when constructing the operator. Use `CloudAgentOperator` for hosted tasks (see [Structured output](#structured-output)) or `AgentOperator` from the separate `mobilerun-agents` add-on for local execution.

**Cost:** cloud tasks can consume credits; local agent tasks can consume LLM tokens.

### Record and replay a macro

Record actions on a local emulator, then publish the replayable steps as a versioned macro. These examples use no cloud resources or LLM tokens.

```python
from pathlib import Path
from mobilerun_core import AsyncMobilerun

from mobilerun.core.runs import ActionRecording
from mobilerun.macro import build_macro

async def record() -> Path:
    async with AsyncMobilerun() as run:
        phone = await run.connect("emulator-5554", backend="local-android-adb")
        async with ActionRecording(phone) as recorded:
            await phone.key("home")
            recorded.finish("succeeded")
        return build_macro(recorded.run_dir / "steps.jsonl", "go-home")
```

Reset the emulator to its initial screen, then replay the path returned by `record()`:

```python
from pathlib import Path
from mobilerun_core import AsyncMobilerun

from mobilerun.macro import MacroPlayer, load_macro

async def replay(path: Path):
    async with AsyncMobilerun() as run:
        phone = await run.connect("emulator-5554", backend="local-android-adb")
        await MacroPlayer(phone).replay_macro(load_macro(path))
```

Use `ScreenRecording` if you also need before/after screenshots and UI state. Recordings and macros use schema 3; re-record older macros. Screen evidence can still contain sensitive data.

### Secrets and recordings

Credential values travel as core `Secret` objects. `vault.type_secret` uses core's protected `type_secret` action: native hooks see `***`, and the phone needs a focused editable field. Pass `extensions=[vault]` to `ActionRecording` or `ScreenRecording` to record `await vault.type_secret("login")` as one replayable credential reference, not a value. Pass the vault in `extensions=` when replaying, too. Screen views and recordings are raw by default. Set `mask=True` on `ScreenProvider` or `ScreenRecording` independently to replace password and held credential values in UI tree text, descriptions and hints with `***` and black out those regions in screenshots. Pass credential providers in `extensions=`.

Direct core `observe()` and `screenshot_bytes()` are not masked; they are intended for your own use. `CloudCredentials` masks values fetched during its current session. Matching uses exact strings, so partial or reformatted text in non-password fields is not caught. See [credential masking limits](mobilerun/core/credentials/README.md#limits), including screenshot bounds.

Tool arguments are recorded. Take vault references or `Secret`, never raw passwords; a `Secret` argument is never written, and that call is left out of the macro.

Anything your code reads from the screen yourself — screenshots, UI trees, element text — can contain secrets. That’s a known limit and sometimes what you need. Before you store, log, send or otherwise pass on screen content, make sure it contains no secrets. See [Limits](mobilerun/core/credentials/README.md#limits). When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked.

### Telemetry

The framework itself sends nothing. The agent add-on uses shared [telemetry](mobilerun/telemetry/README.md) (PostHog, with an anonymous ID stored as `user_id` in the config directory). It sends `run_started` (including the raw task goal and run settings), `app_visited` (package, activity and step), and `run_finished` (success, steps and counts). Set `DO_NOT_TRACK=1` to opt out. See [telemetry settings](mobilerun/config/README.md#settings-overview).

### Credentials and vault

Vault access uses your cloud account. A provider only needs `device=` when it types on a phone. For hosted tasks that need credentials, pass `CloudCredentials` in the operator's `extensions=` list; the task gets vault references, not secret values.

```python
from mobilerun.core.credentials import CloudCredentials

async def credentials():
    vault = CloudCredentials()
    try:
        return await vault.list("com.example.demo")
    finally:
        await vault.close()
```

See [vault_demo.py](tests/demos/vault_demo.py) for save, use and cleanup.

For local typing, use a private YAML or JSON file with `FileCredentials`. The file must not be readable by other users (`chmod 600 secrets.yaml`). Supply a credential name from that file and focus an editable field on the unlocked device first. This example uses no LLM tokens.

```python
from mobilerun_core import AsyncMobilerun

from mobilerun.core.credentials import FileCredentials

async def local_credentials(credential_name: str):
    async with AsyncMobilerun() as run:
        phone = await run.connect("emulator-5554", backend="local-android-adb")
        provider = FileCredentials("secrets.yaml", device=phone)
        try:
            await provider.type_secret(credential_name)
        finally:
            await provider.close()
```

See [credentials](mobilerun/core/credentials/README.md) for file format and provider details. Keep secrets out of prompts and version control.

### Phone numbers and mailboxes

**Cost:** renting a number or creating a mailbox can incur charges. These demos ask for confirmation and release new resources unless `--keep` is used.

```bash
python -m tests.demos.phone_demo --country US
python -m tests.demos.mailbox_demo
```

Send an SMS or email containing a code from another account when prompted. `phone_demo --bind` also creates a cloud phone. See [proxy_demo.py](tests/demos/proxy_demo.py) for selecting a proxy on an existing cloud phone; proxy use can cost money and changes that phone's configuration.

### Cloud webhooks

With cloud credentials configured, register an HTTPS receiver you control and test it using the returned endpoint ID:

```bash
mobilerun webhook register https://receiver.example/results
mobilerun webhook ping ENDPOINT_ID
```

Save the one-time signing secret securely. Registration creates an endpoint but does not purchase resources. Use the endpoint ID in the cloud workflow that sends the results. See the [webhook CLI](mobilerun/cli/README.md#webhook) and [Python API](mobilerun/core/webhooks/README.md).

### Structured output

**Cost:** a hosted task and use of the cloud phone can incur charges. Set `MOBILERUN_API_KEY` and pass the ID of an existing ready cloud phone.

```python
from pydantic import BaseModel
from mobilerun_core import AsyncMobilerun

from mobilerun.clients.cloud.transport.client import cloud_client
from mobilerun.core.operator.cloud import CloudAgentOperator

class AndroidVersion(BaseModel):
    version: str

async def structured(device_id: str):
    async with AsyncMobilerun() as run, cloud_client() as client:
        phone = await run.connect(device_id, backend="cloud")
        operator = CloudAgentOperator(client=client)
        result = await operator.do(phone, "Find the Android version", output=AndroidVersion)
        return result.output
```

From a source checkout, run `python -m tests.demos.task_demo` for the complete cloud lifecycle, task and structured-output example. Demos are excluded from the built wheel; see the [demo table](tests/demos/README.md) for prerequisites and costs.

## CLI overview

Run `mobilerun --help` or `mobilerun COMMAND --help`. The base CLI includes `device`, `macro`, `account`, `credentials`, `number`, `mailbox`, `proxy`, `task`, `webhook`, `workspace`, `skills`, `mcp`, and `doctor`. `mobilerun device set-default <id>` saves a default device; `mobilerun device unset-default` clears it. The `agent` group requires the separate add-on. See the [CLI guide](mobilerun/cli/README.md).

Cloud reboot, termination, metered resume, app uninstall, Android Portal setup or repair, and ADB network connect or disconnect require confirmation or `--yes`. Saving an already connected device as the default does not require confirmation. A first `mobilerun proxy bind` does not prompt for approval; replacing an active proxy requires `--force` or interactive confirmation.

## Skills for coding agents

```bash
mobilerun skills list
mobilerun skills install --all --agent claude-code
```

Use `--project` for project scope or `--dir PATH` for a custom location. See [skills](skills/README.md) and [mobile-harness](https://github.com/droidrun/mobile-harness) for local and cloud device control. Contributors should initialize the skills submodule with `git submodule update --init`.

## Coding-agent MCP

Run `mobilerun mcp install --agent codex` to connect the public Mobilerun MCP server. OAuth is the default; `--api-key` uses the `MOBILERUN_API_KEY` environment variable without saving its value. Add `--project` for project scope. See [MCP setup](mobilerun/mcp/README.md).

## Framework vs Cloud

| | Mobilerun Framework | Mobilerun Cloud |
| --- | --- | --- |
| Best for | Local agent execution and code-level control | Managed devices, API workflows and hosted execution |
| Runtime | Your machine | Mobilerun-managed infrastructure |
| Interface | CLI, Docker and Python API | Dashboard, REST API, SDKs and MCP |

### Which should I choose?

Choose the **Framework** to run agents locally with direct control over code. Choose [**Cloud**](https://cloud.mobilerun.ai) for managed phones, fleet workflows and hosted tasks. The framework can also connect to Cloud devices.

### Cloud device types

| Type | What it is | Useful for |
| --- | --- | --- |
| Personal | Your own hardware connected to Cloud | Automation on devices you own |
| Cloud phone | Hosted virtual phone | Scalable device workflows |
| Hosted physical phone | Real hardware | QA requiring real device behavior |

## Example use cases

- Mobile app QA and regression testing, including onboarding and sign-in flows.
- Test the same flow across devices and OS versions.
- Diagnose failures with screenshots, UI state and trajectories.
- Automate repetitive mobile workflows or extract data from native apps.
- Run scheduled or event-driven workflows through Cloud.

## Demo videos

### Book accommodation from a prompt

[![Mobilerun booking accommodation](assets/static-images/demo-apartment-search.gif)](https://youtu.be/VUpCyq1PSXw)

### Find trending content

[![Mobilerun finding trending content](assets/static-images/demo-reddit-trends.gif)](https://youtu.be/7V8S2f8PnkQ)

## Part of Mobilerun

- [Mobilerun Portal](https://github.com/droidrun/mobilerun-portal): Android device control.
- [mobilerun-ios](https://github.com/droidrun/mobilerun-ios-releases): connect an iPhone over USB.
- [iOS Portal](https://github.com/droidrun/ios-portal): control an iOS Simulator.
- [mobile-harness](https://github.com/droidrun/mobile-harness): local and cloud device control for coding agents.
- [Mobilerun Cloud](https://mobilerun.ai): managed devices and APIs, including [Python](https://github.com/droidrun/mobilerun-sdk-python) and [TypeScript](https://github.com/droidrun/mobilerun-sdk-typescript) SDKs.

## Package map

See [mobilerun/README.md](mobilerun/README.md) for package responsibilities, source demos and related guides.

## Documentation

- [Framework quickstart](https://docs.mobilerun.ai/framework/quickstart) and [Cloud quickstart](https://docs.mobilerun.ai/quickstart)
- [Device setup](https://docs.mobilerun.ai/framework/guides/device-setup) and [CLI guide](https://docs.mobilerun.ai/framework/guides/cli)
- [SDK reference](https://docs.mobilerun.ai/framework/sdk/reference) and [custom tools](https://docs.mobilerun.ai/framework/features/custom-tools)
- [Agent architecture](https://docs.mobilerun.ai/framework/concepts/architecture), [structured output](https://docs.mobilerun.ai/framework/features/structured-output) and [tracing](https://docs.mobilerun.ai/framework/features/tracing)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and tests.

## License

Mobilerun is licensed under the [MIT License](LICENSE).

## Security checks

With the development dependencies installed, run:

```bash
bandit -r mobilerun
safety scan
```
