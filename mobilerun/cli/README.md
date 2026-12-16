# cli/

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/cli/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/cli/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/cli/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/cli/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/cli/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/cli/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/cli/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/cli/README.md)

Core's CLI. Feature packages keep their own CLI inside their folder.

Command-line entry point and command groups. Run `mobilerun COMMAND --help` for flags and arguments. Old top-level aliases are unavailable; use `account login` or `device list` instead.

## Quick example

```sh
mobilerun device list
mobilerun device input tap 200 200 emulator-5554
```

## Connect a phone

For a local Android emulator, start it and install Portal once with
`mobilerun device setup emulator-5554`. For a USB Android phone, enable USB
debugging, accept the prompt, find its serial with `mobilerun device list`, and
run `mobilerun device setup SERIAL` for screen labels.

For Android wireless debugging, pair once with `adb pair HOST:PAIRING_PORT`,
then use `mobilerun device set-default HOST:PORT` with the address on the main
Wireless debugging screen. The connection port differs from the pairing port.

For Android Portal HTTP, enable its HTTP server and use its required token on a
trusted network. For an iPhone, connect it over USB and start [mobilerun-ios](https://github.com/droidrun/mobilerun-ios-releases)
with `mobilerun-ios --local UDID`; an iOS Simulator running Portal uses port 6643.

```python
import os

from mobilerun_core import Mobilerun

with Mobilerun() as run:
    # Choose one endpoint; set the token from Android Portal in the environment.
    phone = run.connect(url="http://PHONE_IP:8080", platform="android", token=os.environ["MOBILERUN_DEVICE_TOKEN"])
    # For iOS instead: phone = run.connect(url="http://localhost:8080", platform="ios")
    phone.tap_text("Settings")
```

Available actions vary by backend; `tap_text` depends on the visible label and
does not guarantee a stable script. For input and screen inspection:

```sh
mobilerun device app start com.android.settings DEVICE  # Android
mobilerun device input type "hello" DEVICE
mobilerun device screen screenshot DEVICE
mobilerun device screen ui DEVICE
```

See [device setup](https://docs.mobilerun.ai/framework/guides/device-setup), the
[SDK reference](https://docs.mobilerun.ai/framework/sdk/reference), and
[async recordings](../core/runs/README.md).

### Cloud phone

Sign in with `mobilerun account login`, or set `MOBILERUN_API_KEY`. Cloud phone
creation requires a Connect proxy ID, not a custom proxy URL. Reuse an existing
ID from `mobilerun proxy list`, or create one as below. Phone time and residential
traffic use included allowances first, then prepaid balances and permitted paid
overage. Creation may incur charges.

```sh
mobilerun proxy create --country US --type residential  # prints PROXY_ID
mobilerun device cloud create --proxy PROXY_ID --name "My phone" --plan minute  # prints DEVICE_ID
```

For bare Python `Mobilerun()` or `AsyncMobilerun()` connections, a saved CLI
login is not enough. Set `MOBILERUN_API_KEY` and set `MOBILERUN_BASE_URL` to
`https://api.mobilerun.ai/v1` in the environment. Connect with
`run.connect("DEVICE_ID")` inside a `with Mobilerun() as run:` block, as above.
The CLI accepts the same ID. Stop a
Cloud Android phone with `mobilerun device cloud stop DEVICE_ID` to keep its
data, or delete it and its data with `mobilerun device cloud terminate DEVICE_ID`.
After termination, release `PROXY_ID` with `mobilerun proxy release PROXY_ID`
only if you created it and no longer need it; never release a reused proxy. Clean
up resources created for the example even if a later step fails. See the
[cloud devices guide](https://docs.mobilerun.ai/cloud-devices).

## Command tree

```text
mobilerun
├── account: login, logout, status
├── completion
├── credentials: manage cloud vault or local credentials for agents and macros
├── device
│   ├── list, set-default, unset-default, ping, setup
│   ├── app: install, list, open, start, stop, uninstall
│   ├── cloud: create, reboot, rename, resume, status, stop, terminate
│   ├── file: list, pull, push, rm
│   ├── input: clipboard (get, set), long-press, press, swipe, tap, type
│   ├── screen: screenshot, ui
│   └── settings: language (get, set), location (get, reset, set), timezone (get, set)
├── doctor
├── macro: list, replay
├── mailbox: code, create, included, list, messages, release, status
├── mcp: install, uninstall, list
├── number: bind, code, countries, create, included, list, messages, release, send, status, unbind
├── plugins: list
├── proxy: bind, countries, create, included, list, release, status
├── skills: install, list, show, uninstall
├── task: list, run, status, stop, trajectory
├── webhook: delete, get, list, ping, register
└── workspace: current, apps (list, remove, upload), files (download, list, rm, upload)
```

The optional `mobilerun-agents` add-on provides the `agent` group when installed;
it is not yet publicly published.

Cloud resources and agent runs can incur charges. Device commands select an explicit
device first, then a saved default or a discovered device; see [device commands](devices/README.md).
Overwriting an existing credential requires an interactive confirmation.

The CLI confirms chargeable actions, including proxy, number and mailbox creation,
SMS, tasks, uploads and metered phone create/resume. These prompts default to Yes;
`--yes` skips them and is required in non-interactive shells. Number and mailbox
`--plan included_only` also require confirmation, though they cannot rent.
Destructive actions require separate confirmation and default to No.

## Contents

| Path | Purpose |
| --- | --- |
| `app.py` | Root command and lazy registration |
| [auth/](auth/README.md), [`credentials.py`](#credentials) | Authentication and credentials |
| [base/](base/README.md), `doctor.py` | Shared CLI helpers and diagnostics |
| [devices/](devices/README.md) | Device commands and selection |
| [`mailbox.py`](#mailbox), [`phone_number.py`](#phone-numbers), [`proxy.py`](#proxy) | Cloud resources |
| [`workspace.py`](#workspace) | Workspace files and apps |
| [`webhook.py`](#webhook) | Cloud webhook endpoints and one-time signing secrets |
| [`plugins.py`](#plugins) | Installed add-on entry points |
| [`task.py`](#cloud-tasks) | Run, inspect and stop cloud tasks |
| [macro/](../macro/cli/README.md), [skills/](../skills/cli/README.md) | Macro and skill commands |

## Credentials

Cloud agent tasks use the vault. Log in with `mobilerun account login`.
Local credentials are stored in a private YAML file and used by local devices;
they are not sent to cloud tasks. `MOBILERUN_CREDENTIALS_FILE` overrides the
local path. New files and their newly created parent directories are private;
existing files must have no group or world permissions (`chmod 600 FILE`).

```sh
mobilerun credentials list                    # vault and local metadata
mobilerun credentials list --vault --json
mobilerun credentials list --local
mobilerun credentials path
mobilerun credentials path --json
mobilerun credentials save                    # interactive store, app and fields
mobilerun credentials save com.example.app default --field username --field password
mobilerun credentials save com.example.app default --local --from-json credentials.json
cat credentials.json | mobilerun credentials save com.example.app default --from-json -
mobilerun credentials update com.example.app default password --local
mobilerun credentials update com.example.app default password --stdin < password.txt
mobilerun credentials delete com.example.app default password --local
mobilerun credentials delete com.example.app default --yes
```

Only package, name, field names and source are listed. JSON input is an object
mapping supported field names to string values. Prompts hide input. Save confirms
before modifying an existing credential; deletion also requires confirmation
unless `--yes` is supplied. Interactive update and delete can select missing
identifiers. Protect any secret input files and remove them when no longer needed.
Listing and editing do not require a phone. Interactive save can suggest apps
from the configured local Android phone through a borrowed core connection;
otherwise choose a package manually.

`credentials path` shows the resolved local file and whether it exists. Its JSON
output also reports whether the path source is `env` or `default`. Relative
overrides resolve from the current working directory; `~` is expanded.

Cloud stores dotted package names as dashed identifiers. Some existing dashed
names cannot be reversed unambiguously, so they may be shown as stored. Dotted
names are accepted for lookups.

See [configuration](../config/README.md).

## Mailbox

Creating a rented mailbox costs money.

```sh
mobilerun mailbox included --json
mobilerun mailbox create --plan rent
```

Plans: `included` uses included capacity first, then paid checkout; `included_only`
never rents; `rent` skips included capacity. All require confirmation or `--yes`
in non-interactive shells. `included_only` fails when no included capacity remains.

`mailbox status MAILBOX` shows its address and lifecycle state; `mailbox code
MAILBOX` waits for a verification code. Create, status and release support `--json`.

`mailbox messages MAILBOX` lists received emails, and `--json` returns the full
message summaries. The API reports whether a message contains an OTP, but its
history response does not include the code itself. Both commands operate on the
mailbox ID without connecting a phone.

`mailbox release ID...` accepts multiple IDs and returns an array of per-ID results with `--json`.

## Phone numbers

Renting a phone number costs money. Sending SMS can also incur charges.

```sh
mobilerun number included --json
mobilerun number included --country US --json
mobilerun number create --country US --plan rent
mobilerun number bind NUMBER_ID DEVICE_ID
mobilerun number unbind NUMBER_ID
```

Plans: `included` uses included capacity first, then paid checkout; `included_only`
never rents; `rent` skips included capacity. All require confirmation or `--yes`
in non-interactive shells. `included_only` fails when no included capacity remains.
Without `--country`, `number included` lists the remaining included quota for all
countries. Interactive `number create` shows the included quota alongside each
in-stock country; quota is a snapshot, not a reservation.
If a country's quota cannot be fetched, it is shown as unavailable and named
in a warning. The JSON result uses `null` for that country's remaining count.

`number status NUMBER` shows the number, lifecycle state and bound device.
`number messages NUMBER` lists SMS history; `number countries` lists supported
countries. `number send NUMBER TO TEXT` may incur charges and requires
confirmation. Use `--yes` to confirm without
prompting; it is required in non-interactive shells. `number code NUMBER` waits
for a verification code. Create, status, release, messages and countries support
`--json`.

`number release ID...` and `number unbind ID...` accept multiple IDs, confirm once, and return arrays of per-ID results with `--json`. Use `--yes` in automation.
`number bind` and `number unbind` change the server attachment without opening a
phone UI connection. `number bind` won't displace a different number.

## Plugins

Inspect installed add-on entry points with `mobilerun plugins list`. Add
`--check` to load and check entry points; the default lists metadata only.

See the [add-on guide](../addons/README.md) for entry-point contracts.

## Proxy

Manage account-level Connect products and bind a selected Connect ID to a cloud
phone. `proxy status ID` describes an account product, not a phone's binding.

```sh
mobilerun proxy list --included --json
mobilerun proxy countries --type residential
mobilerun proxy status PROXY_ID
mobilerun proxy bind PROXY_ID DEVICE_ID --yes
mobilerun proxy bind PROXY_ID DEVICE_ID --force --yes
```

`bind` selects the cloud phone first, then asks for a proxy if you left out its
ID. Core asks for approval even for the first bind (`--yes` in automation).
If the phone already has an active proxy, also confirm replacement
interactively or pass `--force`.
`--yes` alone never authorizes replacement. Closing the CLI's borrowed connection
leaves the phone and its proxy configured.

`proxy create --country de` **can incur charges** and requires consent. Use
`proxy create --country de --yes` to skip confirmation in automation.
`proxy release ID...` requires consent and can disconnect phones using those
proxies. Create, bind, list, status and release support `--json`; progress goes to
stderr. `proxy included` is the menu shortcut for `proxy list --included`.

See the [proxy extension](../core/proxy/README.md).

## Cloud tasks

Run, inspect and stop Mobilerun Cloud tasks without the agent add-on.
Sign in with `mobilerun account login` or set `MOBILERUN_API_KEY` first.

```sh
mobilerun task run open settings --device PHONE_ID --model MODEL --no-vision --timeout 120 --yes
mobilerun task list --status running --limit 20 --json
mobilerun task status TASK_ID --json
mobilerun task trajectory TASK_ID --out screenshots --json
mobilerun task stop TASK_ID
mobilerun task stop TASK_ID --yes --json
```

`run` may incur charges and requires confirmation or `--yes`. Omit `--device`
in a terminal to select one. `--model`, `--vision/--no-vision`,
`--reasoning/--no-reasoning`, `--timeout` (seconds), and `--max-steps` are
optional; the API decides defaults and limits. The task ID goes to stderr;
`--json` reserves stdout for the result.

`list` shows recent tasks and supports `--status`, `--limit`, and `--json`; the API does not expose a device filter. `status` shows the current state and available results. `stop` asks for
confirmation in a terminal and requires `--yes` in automation. It reports
whether a stop was requested or the task was already finished. `trajectory`
shows recorded events and optionally downloads screenshots to `--out DIR`.
These commands support `--json` and do not make purchases. Trajectories and
screenshots may contain sensitive data.

The commands use the bound `Tasks` adapter from the [cloud clients](../clients/cloud/) and [CLI helpers](base/README.md).

## Webhook

Manage the current organization's webhook endpoints with configured cloud credentials. Registration creates a cloud resource but does not purchase one. To keep the URL out of shell history, omit it and enter it at the visible interactive prompt:

```sh
mobilerun webhook register
mobilerun webhook list --json
mobilerun webhook get ID
mobilerun webhook ping ID
mobilerun webhook delete ID --yes
```

Enter the URL. Registration defaults to flow results (`workflow.step.emit`). Use the returned ID as `endpointId` in a flow's `webhooks.send` step. To override the default, pass `--event-type EVENT` once per event; the backend validates the filter.

The interactive prompt echoes the URL as you type. With no ID, `get`, `ping` and `delete` let you pick an endpoint in a terminal. In noninteractive use, pass the endpoint ID and use `--yes` to confirm deletion. Delete only an endpoint you own or are authorized to remove. `ping` sends a signed test POST, reports the receiver's HTTP status if available, and exits nonzero if delivery fails.

A matching URL returns the existing ID without changing the endpoint or revealing a signing secret. If the endpoint is inactive, blocked, or excludes any requested event, registration exits nonzero and explains why. On creation, store the signing secret immediately. `register URL --json` includes it in `secret` on stdout, so keep stdout out of logs. If a create is replayed without its secret, the SDK's `client.webhooks.rotate_secret(id)` replaces it immediately; update the receiver to verify with the new secret. List, get and the endpoint picker show full destination URLs, including query strings; share output carefully.

See the [core API](../core/webhooks/README.md).

## Workspace

`mobilerun workspace current` shows the current credential's workspace owner ID
and user ID; `--json` also includes its authentication method and optional API
key ID. `mobilerun account status` shows the same workspace owner ID. The API
does not provide workspace names or API-key names and permissions here.

`mobilerun workspace files` and `mobilerun workspace apps` each offer `list`,
`upload`, and removal. Files use `rm` (with a hidden `remove` alias); apps use `remove`. File downloads use `files download FILE_ID [DEST]`. Removal requires interactive confirmation or `--yes`.
Use `mobilerun device file push --file-id <id>` and `mobilerun device app install
--app-id <id>` to put workspace items on devices.

```sh
mobilerun workspace files list --json
mobilerun workspace apps list --json
```

Workspace storage is metered. `workspace files upload` and `workspace apps upload`
require confirmation. Pass `--yes` for non-interactive approval. Installing from a
local APK onto a cloud phone also requires confirmation because it uploads to the
app library. Local-device installs and `--app-id` installs do not upload.

File upload accepts multiple paths; with `--json` it returns an array of uploaded
files. File download and removal, and app upload and removal, also accept `--json`.
Progress and confirmations are written to stderr.

`workspace files rm ID...` (also `remove`) and `workspace apps remove ID...` accept multiple IDs and return arrays of per-ID results with `--json`.
