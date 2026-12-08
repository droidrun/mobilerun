# cloud/

**Purpose:** Cloud adapters for framework-owned account resources, authentication and signed transfers. `mobilerun-core` owns native phone operations and lifecycle.

**What belongs here / what doesn't:** Put cloud account access and OAuth flows here, not CLI presentation.

**Contents:**

- `__init__.py` — Package marker.
- `resources/api_keys.py` — `ApiKeys` validates account API keys.
- `billing/operations.py` — Authoritative operation billing minima and labels.
- `billing/policy.py` — Validates billing modes and translates guarded SDK preferences.
- `billing/checkout.py` — `PaymentFlow` polls checkout and activation without presentation or automatic deletion.
- `transport/client.py` — Shared factory for a caller-owned account SDK client.
- `transport/device_flow.py` — `DeviceAuthorization` requests codes, polls for tokens and reads sessions outside the account SDK.
- `transport/error_mapper.py` — `CloudErrorMapper` translates core error facts into framework errors.
- `resources/mailboxes.py` — `Mailboxes` manages account mailboxes and messages.
- `resources/numbers.py` — `Numbers` manages phone numbers and SMS.
- `resources/proxies.py` — `Proxies` manages account Connect proxies.
- `resources/base.py` — `CloudResource` binds billing and connection settings and owns the SDK error boundary.
- `resources/secrets.py` — `Vault` manages credentials; core owns caching and package policy.
- `transport/presigned_transfer.py` — `SignedHTTP` owns raw transfer clients and suppresses sensitive diagnostics.
- `resources/tasks.py` — `Tasks` submits jobs and retrieves progress, status and artifacts.
- `transport/request_options.py` — Request option TypedDicts.

**Examples:**

```python
from mobilerun.clients.cloud.resources.numbers import Numbers
from mobilerun.models import Billing

numbers = Numbers(billing=Billing.NO_COMMERCE)
countries = await numbers.countries()
owned_numbers = await numbers.list()
```

**Depends on / used by:** Uses shared configuration, the core async factory and the account SDK; used by framework extensions and CLI commands.

## Cloud phones

Pass a caller-owned `mobilerun_core.AsyncMobilerun` with an approval gate and a
preselected `ConnectProxyRef`. The adapter never buys a proxy, changes `keep`,
substitutes a minute plan, or bypasses core approval.

```python
from mobilerun.clients.cloud.billing.policy import require
from mobilerun_core import ConnectProxyRef

# Can incur per-minute charges. The factory's HITL gate must approve creation.
require("AsyncMobilerun.create_cloud", None)
phone = await run.create_cloud(proxy=ConnectProxyRef(id=proxy_id), plan="minute")
async with phone:
    await phone.observe()
```

Core terminates the phone on close unless you pass `keep=True`. Only
`plan="minute"` supports `keep=False`. For `plan="subscription"` or `plan="auto"`,
pass both the explicit plan and `keep=True`. See [Billing](#billing) for the
required billing check. Connecting to an existing ID never transfers phone
ownership. Use `run.list_cloud_devices()` for discovery and
`run.cloud_device(id)` for status (`refresh()`), readiness, stop, resume, reboot,
reset, rename and termination without a UI connection.

Use the core `AsyncDevice` for phone app installation, device file transfers,
and device proxy settings. Use [Workspace](../../core/WORKSPACE.md) for account
apps and files, and [CloudWebhooks](../../core/webhooks/README.md) for endpoints.

## App library

`Workspace().upload_app(path, billing="paid")` uses core to inspect an APK with Android build-tools `aapt`,
hashes it, and uploads it to the cloud library. Install Android SDK build-tools
and set `ANDROID_HOME`/`ANDROID_SDK_ROOT` or put `aapt` on `PATH`.

```python
from mobilerun import Workspace

app = await Workspace().upload_app("counter.apk", billing="paid")
```

## Billing

Account resource adapters default to `MOBILERUN_BILLING` (normally `paid`). Pass
`billing=` when constructing the adapter to set its policy, or on `Proxies.buy`,
`Numbers.create`, `Mailboxes.create`, `Numbers.send`, or `Tasks.run` to override it for one
call. The standalone SDK factory still requires explicit billing. Enum values
and strings work. An invalid mode raises `BillingError`; a mode below the
operation's minimum raises `BillingRequired` before transport. The order is
`NO_COMMERCE < INCLUDED < PAID`. Import billing enums from `mobilerun.models`.

The framework's phone-creation preflight uses
`require("AsyncMobilerun.create_cloud", billing)` and requires `paid`. Direct
`mobilerun_core` callers do not use the framework operation table, and core does
not read `MOBILERUN_BILLING`; they must apply their own subscription-only
`included` policy: `Billing.INCLUDED` for `plan == "subscription"` and
`Billing.PAID` otherwise.
Only `subscription` is allowed with `included`; `auto`, `minute`, and an omitted
plan require `paid`. Before calling core's `resume()`, use
`require("cli.device_resume", billing)` for any plan. The framework resume CLI
already runs that check. Pass `None` as `billing` to use the configured mode. Core
approval is separate from billing policy.

Billing is never raised automatically. With `MOBILERUN_BILLING=no_commerce`,
for example, `await Proxies().buy("US")` is refused; pass `billing="paid"` to
explicitly allow the purchase (which may incur charges).

Any resource method accepts a per-call `billing=` override; the minimum comes
from [`billing/operations.py`](billing/operations.py).

For phone creation, `paid` permits any plan and the SDK defaults to `auto`;
`included` is only supported for `subscription` by direct core callers, with no
fallback. Number and mailbox preferences use `included_only` in included mode;
paid mode allows included inventory with paid fallback. The SDK has no
included-only mode for Connect proxy purchases. Task credit overage can incur
pay-as-you-go charges.

An existing Connect proxy ID can be attached through core without buying a proxy.
`Mailboxes` and `Proxies` take billing and optional connection settings at
construction. They never close an SDK client supplied by the caller.
`await Proxies(billing=Billing.NO_COMMERCE).list(included_only=True)` filters
one page to proxies billed as included. Pagination still describes the unfiltered
inventory, so a filtered page can be empty even when more pages are available.
Checkout presentation lives in [utils/checkout](../../utils/checkout/README.md).

See [clients](../README.md).
Every resource method accepts a per-call `billing=` override; the minimum comes from [`billing/operations.py`](billing/operations.py).
