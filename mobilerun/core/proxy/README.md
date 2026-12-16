# Proxy products

The framework chooses and buys proxy products. `mobilerun_core` validates,
applies, and verifies proxy bindings on one phone. Nothing is adopted or
applied automatically when a phone connects.

Cloud proxy constructors and class methods accept a caller-owned
[cloud client](../extensions/README.md#cloud-connections).
Use `client=` to select an account. Creation waits for a purchased proxy to
activate. Explicit release uses the instance's client.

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

from mobilerun.core.proxy import CloudFixedProxy, CloudRotatingProxy

async for entry in CloudFixedProxy.list(included_only=True):
    print(entry.ref.id, entry.status)  # no endpoint or credentials

rotating = await CloudRotatingProxy.create("de", device=phone)  # reuse, never buy
existing = CloudRotatingProxy("proxy-id")  # borrowed, never released on close
status = await phone.proxy_status()
if status.connected and status.protocol == "socks5" and status.reference:
    configured = ConnectProxyRef(status.reference)

await local_android.set_proxy(HttpProxy("proxy.example", 8080))
```

An unidentified active proxy has no reusable Connect reference.
Country selection only reuses an active
residential proxy; it does not request Smart IP or provision implicitly.
Both Connect classes offer `list()`, `get(id)`, and `release()` on the handle.
They have no `included_available()` because the backend has no capacity endpoint;
use `list(included_only=True)` to see included proxies already on the account.
The Connect API has no fixed-versus-rotating flag: `CloudFixedProxy.list/get`
cover the full catalogue, while `CloudRotatingProxy.list/get` only expose
`residential` products. Those rows can appear in both views; `create()` on the
rotating class only selects active capacity and never purchases it.
`CloudSocks5Proxy.from_url(...)` accepts a SOCKS5 URL with optional percent-encoded
userinfo; the resolved core value holds credentials as `Secret`.

`CloudFixedProxy.create(...)` **can incur charges**. If purchase raises
`PaymentRequired`, `await error.wait_until_paid(...)` returns a `CloudFixedProxy` without
another purchase. Extensions wrap existing IDs only, and closing an extension
never releases the proxy or clears a phone. Use
`proxy.release()` for explicit release. Pass `proxy.as_device_proxy()`
to `device.set_proxy()` or `run.create_cloud()` to use the Connect reference.

For raw SDK responses and individual catalogue pages, use the
[bound Proxies adapter](../../clients/cloud/README.md). Prefer class catalogue
methods when you only need product details without credentials.

| File | Purpose |
| --- | --- |
| `base.py` | Core value conversion and three device tools |
| `_connect.py` | Shared Connect catalogue reads, handle and explicit release |
| `cloud_fixed.py`, `cloud_rotating.py` | Wrap existing Connect capacity |
| `cloud_socks5.py` | Bring your own SOCKS5 endpoint |

See [proxy CLI](../../cli/README.md#proxy) and [extensions](../extensions/README.md).
