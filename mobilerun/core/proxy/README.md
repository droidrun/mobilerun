# Connect proxies

Use `Proxies` to open an existing `Proxy` for `tools=`.
In an async function with an open device named `phone`, replace `PROXY_ID` with an existing ID.
Saved proxy configurations and a device's current routing are separate.

```python
from mobilerun_core import Proxies
from mobilerun.core.operator import Operator
from mobilerun.core.proxy import apply_proxy

async with Proxies() as proxies:
    proxy = await proxies.get("PROXY_ID")
    operator = Operator(tools=[proxy, apply_proxy(proxy)])
    operator.preflight(phone)
    tools = {t.name: t for t in operator.tools()}
    state = await tools["proxy_status"].invoke({"id": proxy.id})
    await tools["proxy_apply"].invoke({"id": proxy.id})
```

Use `tools=[proxy]` for cached account status alone. This requires no
device proxy support. Use `tools=[apply_proxy(proxy)]` to grant only
`proxy_apply`. The example selects both. In a mixed selection such as
`[first, apply_proxy(second)]`, only the second ID can change routing.

`proxy_status` reads cached account status only. A handle created by
`from_id` may have no cached status. `proxy_apply` uses the selected
`ConnectProxyRef` on the preflight device. The device must support
`set_proxy` and accept Connect references. Reusing the operator with another
handle fails for apply grants. Preflight a shallow copy on the new
device. Copying fails if the granted resource IDs have changed since operator
construction. Cloud tasks reject proxy handles and apply grants before submission.

For explicit host actions use `await phone.proxy_status()`,
`await phone.set_proxy(value, replace=True)` or `await phone.clear_proxy()`
where supported. Core also provides `HttpProxy` and `Socks5Proxy`.
These SDK grants do not permit replacement, clearing, purchase or release.

Use `select_rotating_proxy` to select existing capacity. Creating new capacity
with `purchase_connect_proxy` may incur charges. Release purchases explicitly
with `release_connect_proxy` when finished.

| File | Purpose |
| --- | --- |
| `account.py` | Catalogue, selection, purchase and release |
| `grants.py` | Select proxy application for a single account ID. |
| `local.py` | `socks5_from_url(url)` parses a SOCKS5 URL into a Core value with opaque credentials. |

Creating capacity with `mobilerun proxy create` may cost money. Never release
a borrowed proxy. See [resource selection](../extensions/README.md#resources).
