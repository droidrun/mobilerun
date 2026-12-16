# Proxy products

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/proxy/README.md)

The framework chooses and buys proxy products. `mobilerun_core` validates,
applies, and verifies proxy bindings on one phone. Nothing is adopted or
applied automatically when a phone connects.

Cloud proxy extensions and `CloudRotatingProxy.select` accept a caller-owned
[cloud client](../extensions/README.md#cloud-connections).

Use `mobilerun.core.proxy.Proxy` to type code that reads proxy status. Fixed,
rotating, and SOCKS5 products inherit the same status implementation.

```python
from mobilerun_core import ConnectProxyRef

from mobilerun.core.proxy import CloudFixedProxy

# This can incur per-minute charges. `run` must also have an approval gate.
phone = await run.create_cloud(proxy=ConnectProxyRef("my-connect-id"), plan="minute")

# Wrap only when you want the extension tools.
selected = CloudFixedProxy(ConnectProxyRef("another-connect-id"), device=phone)
await selected.apply(replace=True)
status = await selected.status()
```

Give an extension its phone with `device=` before passing it to an operator.
`compile_tools([selected])` exposes `proxy.apply`, `proxy.clear` and
`proxy.status`. The direct Python methods preserve core's typed errors;
compiled tool calls use the framework's generic tool-error boundary.
Cloud phones support Connect IDs and SOCKS5 for live binding; Android ADB
supports HTTP and is the only backend that supports clearing. The current core
factory accepts only Connect IDs for cloud creation.

```python
from mobilerun_core import ConnectProxyRef, HttpProxy

from mobilerun.core.proxy import CloudRotatingProxy, list_connect_proxies

async for entry in list_connect_proxies(included_only=True):
    print(entry.ref.id, entry.status)  # no endpoint or credentials

rotating = await CloudRotatingProxy.select("de")  # reuse, never buy
existing = CloudRotatingProxy("proxy-id")  # borrowed, never released on close
status = await phone.proxy_status()
if status.connected and status.protocol == "socks5" and status.reference:
    configured = ConnectProxyRef(status.reference)

await local_android.set_proxy(HttpProxy("proxy.example", 8080))
```

## Proxy choices

| Product | Create or select | Use |
| --- | --- | --- |
| Standard residential | `await CloudRotatingProxy(country="US")` or `mobilerun proxy create --country US --type residential` | Cloud phone binding or creation |
| Dedicated residential | `await CloudFixedProxy(country="US")` or `mobilerun proxy create --country US --type dedicated_residential` | Cloud phone binding or creation |
| Mobile | `mobilerun proxy create --country US --type mobile` | Cloud phone binding or creation |
| Existing Connect ID | `CloudRotatingProxy("PROXY_ID")` or `mobilerun proxy bind PROXY_ID DEVICE_ID` | Cloud phone binding or creation; borrowed, not released |
| Custom SOCKS5 | `CloudSocks5Proxy.from_url(...)` | Cloud phone binding |
| Custom HTTP | `await local_android.set_proxy(HttpProxy(...))` | Local Android ADB |

Purchasing can incur charges. Release a purchased proxy after use, but never
release a borrowed ID:

```python
from mobilerun.core.proxy import CloudRotatingProxy

proxy = await CloudRotatingProxy(country="US")
try:
    print(proxy.id)  # Connect ID for cloud phone creation
    # Use the proxy while needed.
finally:
    await proxy.close()  # releases this owned purchase
```

An unidentified active proxy has no reusable Connect reference.
Country selection only reuses an active
residential proxy; it does not request Smart IP or provision implicitly.
`CloudSocks5Proxy.from_url(...)` accepts a SOCKS5 URL with optional percent-encoded
userinfo; the resolved core value holds credentials as `Secret`.

Awaiting `CloudFixedProxy(country=...)` or `CloudRotatingProxy(country=...)` **can
incur charges**. A successfully returned product owns the purchase; call its
`close()` to release it. Close never clears a phone or releases a borrowed ID.
Pass `keep=True` to retain newly created capacity on close.
If purchase raises `PaymentRequired`, `await error.wait_until_paid(...)` returns
the owned extension without another purchase.
Use `purchase_connect_proxy(...)` for a persistent purchase and
`release_connect_proxy(id)` for explicit release. The purchase result carries a
`ref` you can pass to `device.set_proxy()` without rebuilding it.

For raw SDK responses and individual catalogue pages, use the
[bound Proxies adapter](../../clients/cloud/README.md). Prefer the account
functions above when you only need product details without credentials.

| File | Purpose |
| --- | --- |
| `base.py` | Core value conversion and three device tools |
| `account.py` | Safe Connect catalogue, purchase, status and release |
| `cloud_fixed.py`, `cloud_rotating.py` | Select Connect capacity; explicit owned purchase |
| `cloud_socks5.py` | Bring your own SOCKS5 endpoint |

See [proxy CLI](../../cli/README.md#proxy) and [extensions](../extensions/README.md).
