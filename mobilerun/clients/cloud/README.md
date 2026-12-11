# cloud/

**Purpose:** Cloud adapters for framework-owned account resources, authentication and signed transfers. `mobilerun-core` owns native phone operations and lifecycle.

**What belongs here / what doesn't:** Put cloud account access and OAuth flows here, not CLI presentation.

**Contents:**

- `__init__.py` — Package marker.
- `resources/api_keys.py` — `ApiKeys` validates account API keys.
- `billing/checkout.py` — `PaymentFlow` polls checkout and activation without presentation or automatic deletion.
- `transport/client.py` — Shared factory for a caller-owned account SDK client.
- `transport/device_flow.py` — `DeviceAuthorization` requests codes, polls for tokens and reads sessions outside the account SDK.
- `transport/error_mapper.py` — `CloudErrorMapper` translates core error facts into framework errors.
- `resources/mailboxes.py` — `Mailboxes` manages account mailboxes and messages.
- `resources/numbers.py` — `Numbers` manages phone numbers and SMS.
- `resources/proxies.py` — `Proxies` manages account Connect proxies.
- `resources/base.py` — `CloudResource` binds connection settings and owns the SDK error boundary.
- `resources/secrets.py` — `Vault` manages credentials; core owns caching and package policy.
- `transport/presigned_transfer.py` — `SignedHTTP` owns raw transfer clients and suppresses sensitive diagnostics.
- `resources/tasks.py` — `Tasks` submits jobs and retrieves progress, status and artifacts.
- `transport/request_options.py` — Request option TypedDicts.

**Examples:**

```python
from mobilerun.clients.cloud.resources.numbers import Numbers
numbers = Numbers()
countries = await numbers.countries()
owned_numbers = await numbers.list()
```

**Depends on / used by:** Uses shared configuration, the core async factory and the account SDK; used by framework extensions and CLI commands.

## Cloud phones

Pass a caller-owned `mobilerun_core.AsyncMobilerun` with an approval gate and a
preselected `ConnectProxyRef`. The adapter never buys a proxy, changes `keep`,
substitutes a minute plan, or bypasses core approval.

```python
from mobilerun_core import ConnectProxyRef

# Can incur per-minute charges. The factory's HITL gate must approve creation.
phone = await run.create_cloud(proxy=ConnectProxyRef(id=proxy_id), plan="minute")
async with phone:
    await phone.observe()
```

Core terminates the phone on close unless you pass `keep=True`. Only
`plan="minute"` supports `keep=False`. For `plan="subscription"` or `plan="auto"`,
pass both the explicit plan and `keep=True`. Connecting to an existing ID never transfers phone
ownership. Use `run.list_cloud_devices()` for discovery and
`run.cloud_device(id)` for status (`refresh()`), readiness, stop, resume, reboot,
reset, rename and termination without a UI connection.

Use the core `AsyncDevice` for phone app installation, device file transfers,
and device proxy settings. Use [Workspace](../../core/WORKSPACE.md) for account
apps and files, and [CloudWebhooks](../../core/webhooks/README.md) for endpoints.

## App library

`Workspace().upload_app(path)` uses core to inspect an APK with Android build-tools `aapt`,
hashes it, and uploads it to the cloud library. Install Android SDK build-tools
and set `ANDROID_HOME`/`ANDROID_SDK_ROOT` or put `aapt` on `PATH`.

```python
from mobilerun import Workspace

app = await Workspace().upload_app("counter.apk")
```

## Resource access

API key permissions control resource access. Purchases can incur charges.
An existing Connect proxy ID can be attached through core without buying a proxy.
Adapters accept optional connection settings and never close an SDK client supplied by the caller.
`await Proxies().list(included_only=True)` filters
one page to proxies billed as included. Pagination still describes the unfiltered
inventory, so a filtered page can be empty even when more pages are available.
Checkout presentation lives in [utils/checkout](../../utils/checkout/README.md).

See [clients](../README.md).
