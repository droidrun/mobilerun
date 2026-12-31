# cloud/

**Purpose:** Cloud adapters for framework-owned account resources, authentication and signed transfers. `mobilerun-core` owns native phone operations.

**What belongs here / what doesn't:** Put cloud account access and OAuth flows here, not CLI presentation.

**Contents:**

- `__init__.py` — Package marker.
- `resources/api_keys.py` — `ApiKeys` validates account API keys.
- `resources/identity.py` — `Identity` looks up the current workspace.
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

**Depends on / used by:** Uses shared configuration, device collections and the account SDK; used by framework extensions and CLI commands.

## Cloud phones

Create a phone with the CLI (`mobilerun device cloud create`) or the raw SDK;
then open it with `Devices` authenticated to the same account. The raw SDK
example uses `MOBILERUN_API_KEY`, not the framework's saved login.

```python
from mobilerun_core.domains.cloud import CloudClient
from mobilerun_core import Devices

async with CloudClient() as sdk, Devices(client=sdk) as devices:
    inventory = [phone.info() async for phone in devices.list()]
    async with await devices.get(device_id) as phone:
        await phone.observe()
```

Creating a phone may incur charges. The creator is responsible for terminating
it. Use `sdk.devices.retrieve(id)` for status and the SDK or CLI for lifecycle
operations. Opening an existing ID never transfers phone ownership.

Use the core `Device` for phone app installation, device file transfers,
and device proxy settings. Use [Workspace](../../core/WORKSPACE.md) for account
apps and files, and [CloudWebhooks](../../core/webhooks/README.md) for endpoints.

## App library

`Workspace().upload_app(path)` uses core to inspect an APK with Android build-tools `aapt`,
then uses the SDK to upload it to the cloud library. Install Android SDK build-tools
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
