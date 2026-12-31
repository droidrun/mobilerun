# Changelog

## Unreleased

- Use `AppTask.run_all` to work in another app while waiting to recheck
  a result on the same phone. [Example and limits](mobilerun/core/operator/README.md#check-one-app-while-another-works).
- After a device command succeeds, the CLI reports the platform and backend
  at most once per installation per UTC day. Set `DO_NOT_TRACK=1` to opt out.
- Telemetry includes the framework version and CI flag and buffers up to 16
  events in order while the client starts.

## 2.0.0

### Added

- Run any installed operator with `mobilerun agent run "goal" --operator NAME`.
  Operators can register custom options under `mobilerun.operator_cli`.
  The CLI prints the answer or failure reason and available run details.
- Use `--mask` and `--mask-recording` with `mobilerun macro replay --on-mismatch agent`.
- `mobilerun account login` saves scoped API keys and shows a QR code alongside
  the link and code on supported terminals. `mobilerun account status` shows
  the keys' permissions and expiry.
- Extensions and operators expose `is_cloud` to identify eligibility for hosted Mobilerun scripts.
- Start a local task with `Operator.run(device=..., task=...)` or use `Tasks(device=..., agent=...)` to retain runs.
- Framework tool dispatch exposes task-local `tool_hooks(before=, after=)` for
  extension, bound native and local tools. Local tools can dispatch with `run_tool`.
- Read the original inputs through `Operator.selection` and the non-extension
  inputs through `Operator.resources`. Both properties are read-only.
- Local operators accept standalone extensions, domain handles and bound methods together.
  A number handle grants inbound reads. A proxy handle grants cached status.
  Select `apply_proxy(proxy)` separately to change routing on the preflight device.
- Declare extension methods with `@tool`.
  Install `mobilerun[functions]` for optional Functions device bindings.

### Changed

- Masked views, recordings and macro replay reject file and cloud credentials before capture. Use `DictCredentials` or turn masking off.
- Pass operator selections in `tools=`.
  Operator plugins must accept `tools=` alone.
- `credential_type_field` lists known field names and rejects fields missing from the selected credential.
- Map Core cloud collection SDK errors to CLI status hints and preserve missing
  device and vault package handling.
- Local tasks explain failures and cancellation in SDK wait errors and flag common setup mistakes.
- Action and screen recorders include extension calls by default. Pass
  `extensions=` to restrict recorded extensions to those instances. Enter the
  recorder before starting child tasks that should record extension calls.
  Macros with extension steps need `MacroPlayer(extensions=...)` for replay.
- `Extension.recorder` is read-only.
- Local tool calls add evidence rows while preserving their replayable device
  and extension steps.
- Core 3 removes `hitl_gate=`. The CLI keeps its device confirmations and
  `--yes`. Refusals report the reason, such as `Error: not approved`, and
  exit with status 1.

### Fixed

- Local credential commands identify missing credentials and fields without revealing their values.
- Device file commands explain when the requested file does not exist on the phone.
- The location command validates coordinates before opening a device connection.

### Removed

- Removed the `mobilerun number bind` and `mobilerun number unbind` commands,
  `telephony.attach` and `telephony.detach` host actions, and the
  `CloudPhoneNumber.attach`, `attach_to_cloud_phone` and `detach` methods.
  Also removed the `attach` and `detach` exports from
  `mobilerun.core.phone_number.cloud` and
  `mobilerun.errors.cloud.NumberAttachmentConflict`.

### Upgrading to 2.0

Install Core 3 and check add-on requirements. Use Core's `Device` in place of
`AsyncDevice` and `mobilerun_core.domains.cloud.CloudClient` for caller-owned
cloud clients. The 1.x resource extensions and their import paths are gone.
Run the calls below inside an async function.
Purchases and SMS sends can incur charges. Supply your own number ID, recipient
and message for SMS. Use an open phone and an operator whose selected credentials come from
`DictCredentials` or `EnvCredentials` for masked recording.

| Removed name or call | Replacement |
| --- | --- |
| `CredentialSource` | `from mobilerun_core.domains import masking_secrets` |
| `CredentialProvider` | `from mobilerun_core.domains import Credentials` |
| `Credential` from Framework models or credentials | `from mobilerun_core import Credential` |
| `CredentialEntry` | `from mobilerun.models import CredentialMetadata` |
| `DictCredentials` | `from mobilerun_core.domains import DictCredentials` |
| `EnvCredentials` | `from mobilerun_core.domains import EnvCredentials` |
| `FileCredentials` | `from mobilerun_core.domains import FileCredentials` |
| `CloudCredentials` | `from mobilerun_core import Credentials` |
| `credentials.file.LocalCredentialStore` | `from mobilerun.core.credentials.store import LocalCredentialStore` |
| `CredentialNotFoundError` | `from mobilerun_core.domains import ResourceNotFound` |
| `CredentialFieldNotFound` | `from mobilerun_core.domains import CredentialFieldMissing` |
| `CredentialDeviceRequired` | `from mobilerun_core.domains import type_credential` takes the device explicitly |
| `Mailbox` | `from mobilerun_core import Mailbox` |
| `CloudMailbox` purchase | `from mobilerun.clients.cloud.resources.mailboxes import Mailboxes` then `await Mailboxes().create()` |
| `PhoneNumber` | `from mobilerun_core import PhoneNumber` |
| `CloudPhoneNumber` purchase | `from mobilerun.clients.cloud.resources.numbers import Numbers` then `await Numbers().create(country="US")` |
| `CloudPhoneNumber.send` | `from mobilerun.core.phone_number.telephony import send` then `await send(number_id, recipient, text)` |
| `mobilerun.core.phone_number.cloud.send` and `wait_ready` | `from mobilerun.core.phone_number.telephony import send, wait_ready` |
| `Proxy` | `from mobilerun_core import Proxy` |
| `CloudFixedProxy` purchase | `from mobilerun.core.proxy import purchase_connect_proxy` then `await purchase_connect_proxy("US", proxy_type="dedicated_residential")` |
| `CloudRotatingProxy` purchase | `from mobilerun.core.proxy import purchase_connect_proxy` then `await purchase_connect_proxy("US", proxy_type="residential")` |
| `CloudRotatingProxy.select` | `from mobilerun.core.proxy import select_rotating_proxy` then `await select_rotating_proxy("US")` |
| `CloudSocks5Proxy` | `from mobilerun.core.proxy import socks5_from_url` |
| `CloudCredentialReference` | `from mobilerun_core import Credential` |
| `CloudTaskInputs` | `from mobilerun.core.operator import CloudAgentOperator` accepts selected cloud credentials directly |
| `Extension.cloud_task_inputs` | `from mobilerun.core.extensions import Extension` and implement `cloud_task_resources` |
| `@function` | `from mobilerun.core.extensions import tool` and use `@tool` |
| `Operator(extensions=...)` | `from mobilerun.core.operator import Operator` then `Operator(tools=[])` |
| `MacroOperator(extensions=...)` | `from mobilerun.macro import MacroOperator` then `MacroOperator(tools=[])` |
| `CloudAgentOperator(extensions=...)` | `from mobilerun.core.operator import CloudAgentOperator` then `CloudAgentOperator(tools=None)` |
| `create_operator` and plugin constructors using `extensions=` | `from mobilerun.core.operator import create_operator, Operator` then `create_operator(Operator, tools=[])` |
| `ScreenProvider(extensions=...)` | `from mobilerun.core.screen import ScreenProvider` then `ScreenProvider(phone, resources=operator.resources, mask=True)` |
| `ScreenRecording(extensions=[vault], mask=True)` | `from mobilerun.core.runs import ScreenRecording` then `ScreenRecording(phone, extensions=operator.extensions, resources=operator.resources, mask=True)` |

Drop `device=` from `DictCredentials`, `EnvCredentials`, and `FileCredentials`
and select one credential for the operator, for example
`credential = await DictCredentials({"login": "..."}).get("/login")`.

Omit `tools` for default actions. Empty selections disable defaults locally
and are rejected for hosted tasks. Pass custom `Extension` instances in
`tools`. [Hosted tasks](mobilerun/core/credentials/README.md#hosted-tasks)
send only the selected cloud credential names grouped by package.

Use `async with` for Core collections. Closing a collection closes its owned
client. Release purchases explicitly when finished, and leave borrowed IDs
alone. The release-on-exit and `keep=` options are gone. Resuming a mailbox
checkout waits for active status and an address within one timeout. A timeout
leaves the mailbox intact. Sending SMS and creating resources can cost money.

For [masked capture](mobilerun/core/credentials/README.md#limits), supply the
same in-memory credentials to views and recorders in `resources=`. Recorders
still accept `extensions=` to filter recorded calls. Existing `vault.type_secret`
rows replay against selected credentials, including custom namespaces.

## 1.0.1

### Breaking / Removed

- Cloud mailbox, phone number, credential and proxy extensions now accept only
  `client=` for connection configuration. Replace `api_key=` or `base_url=`
  with a caller-owned `mobilerun_core.domains.cloud.CloudClient`. Close that client yourself.
  A client you build does not read `MOBILERUN_CLOUD_BASE_URL` or the saved login;
  pass `api_key=` and `base_url=` to it explicitly.

## 1.0.0

### Added

- Paid-action confirmations default to Yes in interactive shells; destructive confirmations default to No.

- `mobilerun task list` lists cloud tasks with status filtering, a limit and JSON output.

- `mobilerun task trajectory TASK_ID` displays task events and can download screenshots with `--out DIR`.

- Cloud task operators accept optional model, vision, reasoning, and server execution timeout settings; omitted values use API defaults. An SDK client is optional.
- Anonymous telemetry plumbing is available as `mobilerun.telemetry`; set `DO_NOT_TRACK=1` to disable it. The legacy config-file `telemetry.enabled: false`, `MOBILERUN_TELEMETRY_ENABLED=false` and `DROIDRUN_TELEMETRY_ENABLED=false` opt-outs are still honored. The framework sends no events on its own.
- Screen views and recordings are raw by default. Set `mask=True` on `ScreenProvider` or `ScreenRecording` independently to replace password and held credential values in UI tree text, descriptions and hints with `***` and black out those regions in screenshots. Pass credential providers in `extensions=`.
- Password-flagged fields are stored unmasked in recordings unless `mask=True`.
- `ToolInvocationError.code` identifies a failure using its stable cloud error code when available, otherwise its exception class name; it never includes the exception message.

### Breaking / Removed

- `number create` and `mailbox create` with `--plan included_only` now require `--yes` in non-interactive shells.

- Create owned proxy extensions with `await CloudRotatingProxy(country="US")` or `await CloudFixedProxy(country="US")` instead of `.purchase()`; wrapping an existing ID remains borrowed.
- The CLI command `mobilerun proxy buy` is renamed to `mobilerun proxy create`; creating a proxy can still incur charges.
- Breaking: `CloudTaskOperator` is renamed `CloudAgentOperator`.
- Vault typing requires a device that supports `type_secret`. In mobilerun-core 2.0.0, this means Android Portal devices only. For a device-bound vault, `check_bind` rejects iOS and screenshot-only devices when native checks are enabled.
- Number and mailbox creation replace `plan=` with `billing_preference=` using API values: `included` means included quota first, then rent; `included_only` never rents; `rent` always rents. Omission uses the server default. CLI `--plan auto` is gone; use `--plan included`. API-owned limits, formats, and enum values are validated by the API instead of a static client copy; country names come from API responses.
- Diagnostic output omits secrets; recordings, screenshots, and UI trees may still contain sensitive values not covered by framework screen masking.
- Client-side billing modes and policy tables were removed: `--billing`, `billing=`, `MOBILERUN_BILLING`, `Billing`, and `BillingRequired` are no longer available. Access comes from the API key scope chosen at key creation. Invalid parameters raise `InvalidParameter`; HTTP 400/422 errors can include a server-provided reason, truncated to 300 characters.

- Each plugin entry-point module, bundled or external, must declare the exact integer `PLUGIN_API_VERSION` it targets. The loader rejects missing or incompatible declarations.
- `CloudPhoneNumber.send()` returns `mobilerun.models.SmsMessage`: use `result.id` instead of `result.data.id`. `messages()` returns the same framework type for each message.
- `id` and `device_id` are only on `CloudPhoneNumber`, not on the generic `PhoneNumber` base.
- `mobilerun.interfaces` was removed. Use the same base class for annotations and implementations:
  - `PhoneNumber` from `mobilerun.core.phone_number`
  - `Mailbox` from `mobilerun.core.mailbox`
  - `CredentialProvider` from `mobilerun.core.credentials` (previously `Credentials`)
  - `Proxy` from `mobilerun.core.proxy`
  - `Webhooks` from `mobilerun.core.webhooks`
  - `Operator` from `mobilerun.core.operator` (previously `Tasks`)
  - The unused `AI` Protocol has no replacement.

The framework uses `mobilerun-core[local]>=2.0.0,<3`. Import native devices, values and errors from `mobilerun_core`; the framework no longer imports driver packages directly.

| Before (framework) | Now |
| --- | --- |
| `Device`, `AndroidDevice`, `IOSDevice`, `CloudDevice`, `RemoteDevice` from `mobilerun`, `mobilerun.core` or `mobilerun.core.devices` | `AsyncDevice` and `AsyncMobilerun` from `mobilerun_core`. Use `await run.connect(...)` for an existing phone or remote session. |
| `DevicePool`, `DeviceWrapper` | No drop-in replacements. Manage core handles directly and loop over them instead of using a pool. |
| `RecordingDevice`, `StealthDevice` | Use `ActionRecording(device)` or `ScreenRecording(device)` from `mobilerun.core.runs` on the original device. Keep actions outside the recording scope to omit them. There is no stealth wrapper. |
| `DriverDevice(driver)` | `AsyncDevice.from_driver(driver)` for a caller-owned driver; declare supported verbs with `supported`. |
| `AndroidDevice(avd=...)` | `await LocalSetup().start_emulator(avd, ...)`. |
| `device.close()` | `await device.aclose()` or an async context manager. The `AsyncMobilerun` context also closes its handles. |
| `device.input_text(...)`, `device.press_button(...)`, `device.press_key_code(...)` | `await device.type(...)`, `await device.key(name_or_code)`. Tap, swipe and drag are core verbs; `swipe` and `drag` use `ms=` and `wait` uses `seconds`. |
| `device.start_app(package, activity)`, `device.install_apk(path)`, `device.open_url(url)`, `InstallOptions`, `Workspace.install_app(app, device)` | Use `await device.start_app(app_id, activity=...)` and `await device.open_deep_link(url)`. Install a local artifact with `await device.install_app(Path(...))` or install from the cloud library on a cloud phone with `await device.install_app(CloudAppRef(...))`. Pass install options as keywords. |
| `device.push_file(path, dest)`, `device.pull_file(remote_path, local_path)` | `await device.push_file(source, device_path)` takes bytes or a local path and a full destination path. `await device.pull_file(device_path)` returns bytes. `list_files` returns core `FileEntry` values; `delete_file` is also a core verb. |
| Framework location, timezone, language and clipboard methods | Core `get/set_location`, `reset_location`, `get/set_timezone`, `get/set_locale` and `get/set_clipboard`. Use `locale`, not `language`. |
| `mobilerun.core.state`: `UIState`, `UIElement`, `StealthUIState`, `DeviceSnapshot`, `UIStateView`; `device.state.refresh()`, `device.screenshot()`, `device.tap_element(index)` | Use core `Observation` and `Element` via `await device.observe(screenshot=True)`. Use `await device.ui()` or `await device.screenshot_bytes()` for standalone reads. Core `tap_element` takes an `Element`. Use `ScreenProvider` for prompt text and `await device.tap_element(snapshot.element(index))` for indexed taps. There is no `StealthUIState` equivalent. |
| `mobilerun.core.state`: `StateProvider`, `AndroidStateProvider`, `IOSStateProvider`, `ScreenshotOnlyStateProvider`; factories `android_state_provider`, `ios_state_provider`, `screenshot_state_provider` and `StateProviderFactory` | Import the provider classes from `mobilerun_core`. Core selects the default provider. The framework provider factories are gone. |
| `StateProviderOptions`, `VisionResizePolicy`, state filters and formatters | Use `ScreenProvider`, `ScreenOptions` and `VisionResizePolicy` from `mobilerun.core.screen`. Import `ScreenView` and `ModelGeometry` from `mobilerun.models.screen`. |
| `mobilerun.models.Location`, `mobilerun.models.UIElement`; framework `ProxyStatus` imports from `mobilerun.models`, `mobilerun.models.proxy` or `mobilerun.core.proxy` | Import `Location`, `Element` and `ProxyStatus` from `mobilerun_core`. |
| `mobilerun.models.DeviceFile`, `mobilerun.clients.cloud.files.list_device_files` | Use `await device.list_files(directory)` with core `FileEntry` values. `WorkspaceFile` still represents an account library file, not a device file. |
| `device.supported_operations`, `DeviceOperationNotSupported` for native calls, framework `NoFocusedInput` and `UnsupportedStateCapability` | Use `device.supports(verb)` and `device.capabilities`; handle core `UnsupportedOperation` and `mobilerun_core.errors.NoFocusedInput`. Protected input uses `await device.type_secret(Secret(value))` and requires verified editable focus. |
| `CredentialLookup`, `PlaceholderError`, `LocalCredentialsNotAllowed` | Removed. |
| `mobilerun.models.billing.Plan` | Use `mobilerun_core.CloudPlan` or its string literals. |
| Framework `DeviceNotReady`, `StateFetchFailed`, `ProxyNotActive` | No one-to-one exceptions. Use the core cloud handle's `wait_ready()`, native `observe()` with core errors, and `proxy_status()` for connected state. |
| `proxy.bind(device, force=True)` | Core binds with `await device.set_proxy(value, replace=True)` and exposes `proxy_status()` and `clear_proxy()` where supported. Framework products still handle catalogue, purchase and selection; `proxy.apply(replace=True)` uses a device supplied explicitly. |
| `ProxyTarget`, `CloudProxyTarget`, `AndroidProxyTarget` in `mobilerun.core.proxy.target` | Use `Proxy.status()` on a framework proxy configured with `device=`, or call the native `device.proxy_status()` directly. |
| `CloudProxy`, `ExistingCloudProxy`, `LocalProxy` | Removed. Pass a core `ConnectProxyRef` for an existing Connect proxy or `HttpProxy` for an HTTP proxy to `device.set_proxy(...)` on a supported backend. |
| `mobilerun.clients.cloud.apps`, `mobilerun.clients.cloud.files`, `mobilerun.clients.cloud.webhooks` | Use `Workspace` for account apps and files, and `CloudWebhooks` for organization webhooks. Use core device methods for on-device operations. |
| New `CloudDevice(...)` or `mobilerun.clients.cloud.devices.create(...)` | Use `await run.create_cloud(...)` with an explicit `ConnectProxyRef`, plan and core approval gate. |
| `MOBILERUN_CLOUD_DEVICE_TYPE` | Pass `device_type=` when provisioning a non-default type; core defaults to Android. |
| `devices.list_devices`, `devices.retrieve`, `devices.set_name` and old cloud lifecycle calls | `await run.list_cloud_devices()` for records; use `run.cloud_device(id)` to `refresh`, `wait_ready`, `rename`, `stop`, `resume`, `reboot`, `reset` or `terminate` without a UI connection. |
| Framework Portal ping, release lookup, setup and Android diagnostic adapters | Use `run.local` for `ping_portal()`, `latest_portal_release()`, setup and `diagnose_android()`. Portal recovery is explicit. |
| `mobilerun.clients.portal.state_fetch.fetch_state_with_retry`, `mobilerun.clients.portal.errors_text.ACCESSIBILITY_SERVICE_NOT_AVAILABLE` | Use native `device.observe()` and handle typed core Portal errors instead of matching error strings. |
| `mobilerun.core.runs.capture.FingerprintCapture`, `mobilerun.core.runs.session.RecordingSession` | Use `ActionRecording` or `ScreenRecording`. They install `device.use_action_hooks(before=..., after=...)`; `ScreenRecording` captures screen evidence. |
| `rec.extension_call(name, args)` and `MacroPlayer(..., recorder=rec)` | Pass `extensions=[...]` to the recorder. Authorized `@function` calls are recorded automatically, including during replay. The low-level recorder method is now `record_extension`. |
| `ScreenProvider(..., credentials=...)` and `ScreenRecording(..., credentials=...)` | Use `mask=True` and `extensions=` to replace password and held credential values in UI tree text, descriptions and hints with `***` and black out their screenshot regions. |
| Device extension registry and `mobilerun.core.extensions.registry.Binding`; `@action` and `@device_action` | Supply `extensions=[...]` to the operator and declare tools with `@function`. |
| `mobilerun.core.extensions.Action`, `ActionSet`, `ActionInfo`, `dispatch_guard`, `BillingRetry`, `iter_sensitive_values` | Use `Tool` and `operator.tools()` for the tool list. `ToolCallInfo` and `tool_dispatch_guard` cover tool dispatch. There is no public extension billing-retry or sensitive-value iterator. |
| `device.do(...)`, `device.expect(...)`, `Tasks.execute(...)`; `Credentials.type_field(...)` | Call `operator.do(device, ...)` or `operator.expect(device, ...)`. For credentials, pass `device=` to the provider and call `type_secret(name, package=..., field=...)`. |
| `mobilerun.utils.geometry`: `Bounds`, `rects_overlap`, `find_uncovered_point`, `find_clear_point` | Read native element bounds from `Element.bounds`; use core `device.tap_element(element)` for native targeting. No drop-in geometry helpers. |
| `mobilerun device action list`, `mobilerun device action call`, `mobilerun device action extensions` | Use explicit CLI commands such as `mobilerun device input tap` for native actions. Declare extension tools in Python; there is no generic CLI dispatcher. |
| `mobilerun device connect` | `mobilerun device set-default` |
| `mobilerun device disconnect` | `mobilerun device unset-default` |
| Device CLI `DeviceTarget` and `base.options` | Use `@device_command`, `@cloud_command` or `@run_command` from `mobilerun.cli.devices.base.device` to inject a core handle. |
| Free functions in cloud account adapters | Bind `Proxies`, `Numbers`, `Mailboxes`, `Secrets`, `Tasks` and `ApiKeys` instances to the account. For credential-free Connect results, use the helpers in `mobilerun.core.proxy`. |

### Changed

- Credential values use core `Secret`; `type_secret` records a protected placeholder. API keys use `SecretStr` in settings.
- An operator takes a device on every call: `await operator.do(device, instruction)` or `await operator.expect(device, condition)`. Choose the operator explicitly, including for hosted tasks.
- Pass extensions to the operator with `extensions=[...]`. Only methods declared with `@function` become tools. `to_atomic` can replace a method with named, zero-argument async tools. Pass `device=` to credentials for typing, use `number.attach(device)` / `number.detach()`, and call mailboxes directly. Hosted tasks receive vault references, not secret values.
- Vault provider provenance (`source`) is optional. Import `CredentialMetadata` from `mobilerun.models`.
- Record native calls on the original device through action hooks. Registered extension calls produce one tool row instead of their nested device actions. The screen recorder settles on a host timer, not a replayable wait.
- `vault.type_secret()` is now a decorated tool when called directly, including dispatch authorization and sanitized `ToolInvocationError` on typing failures.
- Drive a recorded device from one task at a time and never call device actions from hooks. Concurrent actions can interleave, cancelled actions may not produce rows, and closing the device does not wait for in-flight actions.
- New run and macro rows use schema 3: `key(name_or_code)`, `wait(seconds)` and explicit `extension_call` rows. Re-record older runs and macros before replaying them.
- Sensitive macro mismatches raise `MacroMismatch` with a step index and phase but no screen or action data.
- Phones created by a run terminate on close unless `keep=True`. Automatic termination requires `plan="minute"`. Closing a phone connected by ID never terminates it.
- `Workspace.push_file` needs a full destination filename, not a directory. `Workspace.pull_file` uploads bytes read from the device to the account library.
- `Workspace.upload_app` delegates APK upload to `AsyncMobilerun.upload_app` without connecting a device and still returns a framework `App`.
- `mobilerun device screen ui` no longer repairs Portal automatically. A failed read does not restart Portal.
- `mobilerun device input clipboard get` and `set` now work on any device that supports the requested clipboard action, including compatible local Portal devices.
- Webhook registration uses structured `code` values for known errors rather than matching message text.
- Task HTTP 404 responses now raise `CloudResourceNotFound` based on status alone, instead of guessing that a device is missing.
- Device CLI handlers now receive core device handles directly. `device app install`, `device file rm`, and `device settings location set` now require confirmation unless you pass `--yes`. Core also gates app uninstall and cloud lifecycle operations such as stop, reboot, and terminate.
- `CloudPhoneNumber.send()` honors the tool dispatch guard even when called directly from another tool.
- `mobilerun proxy bind` requires core approval even for the first bind and refuses non-interactive use without `--yes`. Replacing an active proxy additionally requires `--force` or interactive confirmation.
- Device discovery and CLI selection use core `DeviceDescriptor` values. CLI JSON and the run file's `{platform, identifier}` shape are unchanged.

### Added

- `mobilerun task run` runs a cloud task on an existing device; charges may apply.
- `mobilerun device cloud create --proxy PROXY_ID` creates a cloud phone. A Connect proxy is required; charges may apply.
- `mobilerun proxy countries` lists Connect proxy countries.
- `mobilerun workspace current` shows the current workspace.
- `Extension.requires`, `Extension.check_bind(device)` and `Operator.preflight(device)` let callers check what an extension needs before running it. Operators now reject extensions bound to another device.
- `ScreenProvider` projects core observations into indexed prompt text with model-to-native coordinate mapping.
- `ActionRecording` stores actions, timestamps and outcomes. `ScreenRecording` adds before/after observations and stores screenshots at their original size.

### Fixed

- Screen recording saves either artifact if the other read fails.
- Number and mailbox payment recovery uses the existing resource ID: `PaymentRequired.resource_id` identifies the pending resource, and checkout timeouts report the ID for recovery in the dashboard without cancelling the resource.
- Resuming a proxy purchase after checkout returns the same type of owned proxy as immediate purchase. Closing it releases the purchased proxy.
- Framework cloud account errors are built from detached core error facts, preserving safe status, request ID and known error codes without retaining the original SDK response.
- Macro replay validates portable calls against core action schemas. Recorded element taps preserve the native tap point and atomic tool calls keep their validation aliases; cloud-only holds and app-data wipes remain unsupported.
- `mobilerun doctor` renders structured ADB and TCP facts, including the forwarded port and distinct missing-forward and unreachable-forward results. `mobilerun device list` includes offline and unauthorized Android devices.

### Internal

- Removed the unused `MacroOperator._execute_macro` hop. Call `operator.do(...)`; subclasses implement `_execute(...)`.
- Removed telephony SDK forwarders from `mobilerun.clients.cloud.devices`, the `mobilerun.cli.base.logging` module, and synchronous `confirm_action()` from `mobilerun.cli.base.safety`.
- Removed the unused `resize_image_to_max_side()` and `resize_image_to_max_side_with_grid()` image helpers and the sandbox `replace_document()` and `create_trigger()` adapters.
- Removed `skills_roots()`; use `skills_root()`.
