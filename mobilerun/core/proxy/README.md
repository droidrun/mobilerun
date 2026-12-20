# Connect proxies

Pass an existing SDK Connect proxy in `extensions=` in place of a proxy
extension. Core exports the account contracts `Proxy` and `Proxies`.
Saved proxy configurations and a device's current routing are separate.

```python
from mobilerun_core.domains import CloudProxies
from mobilerun_core.domains.cloud import CloudClient
from mobilerun.core.operator import Operator
from mobilerun.core.proxy import apply_proxy

async with CloudClient() as client:
    proxy = await CloudProxies(client).get("PROXY_ID")
    operator = Operator(extensions=[proxy, apply_proxy(proxy)])
    operator.preflight(phone)
    tools = {t.name: t for t in operator.tools()}
    state = await tools["proxy_status"].invoke({"id": proxy.id})
    await tools["proxy_apply"].invoke({"id": proxy.id})
```

Use `extensions=[proxy]` for cached account status alone. This requires no
device proxy support. Use `extensions=[apply_proxy(proxy)]` to grant only
`proxy_apply`. The example selects both. In a mixed selection such as
`[first, apply_proxy(second)]`, only the second ID can change routing.

`proxy_status` reads cached account status only. A handle created by
`from_id` may have no cached status. `proxy_apply` uses the selected
`ConnectProxyRef` on the preflight device. The device must support
`set_proxy` and accept Connect references. Reusing the operator with another
handle fails for apply grants. Preflight a shallow copy on the new
device. Copying fails if the granted resource IDs have changed since operator
construction. Cloud tasks reject apply grants before submission. Whole proxy
references reach the server, which currently rejects them with HTTP 422.

For explicit host actions use `await phone.proxy_status()`,
`await phone.set_proxy(value, replace=True)` or `await phone.clear_proxy()`
where supported. Core also provides `HttpProxy` and `Socks5Proxy`.
These SDK grants do not permit replacement, clearing, purchase or release.

## 1.x proxy extensions

```python
from mobilerun.core.proxy import CloudFixedProxy, CloudRotatingProxy

selected = CloudFixedProxy("proxy-id", device=phone)
await selected.apply(replace=True)
status = await selected.status()
rotating = await CloudRotatingProxy.select("de")
```

Selecting existing capacity never buys a proxy. Bind a proxy extension to
the same phone before giving it to a local operator. The extension exposes
`proxy.apply`, `proxy.clear` and `proxy.status` for that phone. A borrowed
ID stays on the account after close. Closing never clears the phone route.

Awaiting a fixed or rotating extension with `country=` **may incur charges**.
Call `await proxy.close()` to release newly created capacity, or set
`keep=True` to retain it. On `PaymentRequired`, resume the same purchase with
`await error.wait_until_paid()`. For a persistent purchase,
`await purchase_connect_proxy("de")` **may incur charges** and returns a
credential-free product. Release it explicitly with `release_connect_proxy`.

| File | Purpose |
| --- | --- |
| `account.py` | Catalogue, selection, purchase and release |
| `legacy/base.py` | Generic proxy extension and device tools |
| `legacy/cloud_fixed.py`, `legacy/cloud_rotating.py` | Connect capacity and ownership |
| `legacy/cloud_socks5.py` | `CloudSocks5Proxy.from_url(url)` with opaque credentials |
| `grants.py` | Select proxy application for a single account ID. |
| `local.py` | `socks5_from_url(url)` parses a SOCKS5 URL into a Core value with opaque credentials. |

Creating capacity with `mobilerun proxy create` may cost money. Never release
a borrowed proxy. See [resource selection](../extensions/README.md#resources).
