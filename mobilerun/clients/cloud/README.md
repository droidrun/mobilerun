# cloud/

**Purpose:** Cloud adapters for framework-owned account resources, authentication and signed transfers. `mobilerun-core` owns native phone operations and lifecycle.

**What belongs here / what doesn't:** Put cloud account access and OAuth flows here, not CLI presentation.

**Contents:**

- `__init__.py` — Package marker.
- `api_keys.py` — `ApiKeys` validates account API keys.
- `billing_policy.py` — `BillingPolicy` authorizes operations and translates SDK billing options.
- `client.py` — Shared factory for a caller-owned account SDK client.
- `device_flow.py` — `DeviceAuthorization` requests codes, polls for tokens and reads sessions outside the account SDK.
- `errors.py` — `CloudErrorMapper` translates core error facts into framework errors.
- `mailboxes.py` — `Mailboxes` manages account mailboxes and messages.
- `numbers.py` — `Numbers` manages phone numbers and SMS.
- `payments.py` — `PaymentFlow` polls checkout and activation without presentation or automatic deletion.
- `proxies.py` — `Proxies` manages account Connect proxies.
- `resource.py` — `CloudResource` binds billing and connection settings and owns the SDK error boundary.
- `secrets.py` — `Vault` manages credentials; core owns caching and package policy.
- `signed_http.py` — `SignedHTTP` owns raw transfer clients and suppresses sensitive diagnostics.
- `tasks.py` — `Tasks` submits jobs and retrieves progress, status and artifacts.

**Examples:**

```python
from mobilerun.clients.cloud.numbers import Numbers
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
from mobilerun.clients.cloud.billing_policy import BillingPolicy
from mobilerun.models import Billing
from mobilerun_core import ConnectProxyRef

# Can incur per-minute charges. The factory's HITL gate must approve creation.
BillingPolicy().require(Billing.PAID, "Create cloud phone")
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

Direct `mobilerun_core` callers bypass framework billing policy: core does not
read `MOBILERUN_BILLING`. Before calling `run.create_cloud`, use
`BillingPolicy(billing).require(minimum, "Create cloud phone")`, where `minimum`
is `Billing.INCLUDED` for `plan == "subscription"` and `Billing.PAID` otherwise.
Only `subscription` is allowed with `included`; `auto`, `minute`, and an omitted
plan require `paid`. Before calling core's `resume()`, use
`BillingPolicy(billing).require(Billing.PAID, "Resume cloud phone")` for any plan.
The framework resume CLI already runs that check. Omit `billing` to use the
configured mode. Core approval is separate from billing policy.

Billing is never raised automatically. With `MOBILERUN_BILLING=no_commerce`,
for example, `await Proxies().buy("US")` is refused; pass `billing="paid"` to
explicitly allow the purchase (which may incur charges).

| Function | Minimum mode |
| --- | --- |
| `client.cloud_client` | `NO_COMMERCE` |
| `ApiKeys.validate` | `NO_COMMERCE` |
| `DeviceAuthorization.request_code`, `poll_token`, `fetch_session` | `NO_COMMERCE` |
| `Numbers.create`, `Mailboxes.create` | `INCLUDED`; `PAID` for `plan="rent"` |
| `Numbers.list`, `retrieve`, `delete`, `countries`, `capacity`, `messages` | `NO_COMMERCE` |
| `Numbers.send` | `PAID` |
| `Mailboxes.list`, `retrieve`, `delete`, `capacity`, `messages`, `otp` | `NO_COMMERCE` |
| `Proxies.buy` | `PAID` |
| `Proxies.list`, `retrieve`, `cancel` | `NO_COMMERCE` |
| `Vault.list`, `list_package`, `create_package`, `save`, `create_field`, `update`, `delete`, `delete_field` | `NO_COMMERCE` |
| `Tasks.run`, `CloudTaskOperator.do`, `CloudTaskOperator.expect` | `PAID` (task credit overage can incur pay-as-you-go charges) |
| `Tasks.progress`, `status`, `stop`, `trajectory`, `screenshots` | `NO_COMMERCE` |

| Mode | Phones | Numbers / mailboxes | Connect proxy |
| --- | --- | --- | --- |
| `no_commerce` | Blocked | Blocked | Blocked |
| `included` | `subscription`, no fallback | `included_only` | Blocked: no SDK-enforced included-only mode |
| `paid` (default) | Any plan; default `auto` | `included` (paid fallback) | Allowed |

An existing Connect proxy ID can be attached through core without buying a proxy.
`Mailboxes` and `Proxies` take billing and optional connection settings at
construction. They never close an SDK client supplied by the caller.
`await Proxies(billing=Billing.NO_COMMERCE).list(included_only=True)` filters
one page to proxies billed as included. Pagination still describes the unfiltered
inventory, so a filtered page can be empty even when more pages are available.
Checkout presentation lives in [utils/checkout](../../utils/checkout/README.md).

See [clients](../README.md).
