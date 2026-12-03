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
from mobilerun.config.settings import get_settings
from mobilerun.models import Billing
from mobilerun_core import ConnectProxyRef

# Can incur per-minute charges. The factory's HITL gate must approve creation.
BillingPolicy(get_settings().MOBILERUN_BILLING).require(Billing.PAID, "Create cloud phone")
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

`Workspace().upload_app(path)` uses core to inspect an APK with Android build-tools `aapt`,
hashes it, and uploads it to the cloud library. Install Android SDK build-tools
and set `ANDROID_HOME`/`ANDROID_SDK_ROOT` or put `aapt` on `PATH`.

```python
from mobilerun import Workspace

app = await Workspace().upload_app("counter.apk")
```

## Billing

Account SDK calls require explicit billing. Pass it when constructing the adapter
or using the standalone SDK factory. Enum values and their strings work; `None`
does not. Each operation declares its minimum explicitly, and renting a number
or mailbox requires `PAID`. Missing billing raises `TypeError`, an invalid mode
raises `BillingError`, and a lower mode raises `BillingRequired`
with `needed`, `given`, and `operation`, all before transport. The order is
`NO_COMMERCE < INCLUDED < PAID`. Import billing enums from `mobilerun.models`.

Before core phone creation, pass your explicit billing mode or the configured
`MOBILERUN_BILLING` (default `paid`) to `BillingPolicy` and call `require`.
Require `INCLUDED` for `plan="subscription"` or `PAID` for `plan="auto"` or
`plan="minute"`. Pass the chosen plan explicitly to `run.create_cloud`.

For a single operation whose guard runs before side effects, call
`await with_billing_retry(operation, billing, yes=False)` from
`mobilerun.utils.billing.retry`. The callback receives the mode for each attempt;
the helper returns `(result, effective_billing)`. It prompts on a terminal only if
the guard rejects the requested mode. `yes=True` authorizes one retry with the
mode required by the guard without a prompt. Only a retry with `PAID` can charge.
It does not retry checkout, transport errors,
or an exhausted included quota. Do not wrap a batch or a callback that may do work
before hitting a billing guard.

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
| `Tasks.run` | `INCLUDED` (consumes task credits) |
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
