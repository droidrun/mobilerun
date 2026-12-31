# Connect proxies

Use `Proxies` to open an existing `Proxy` for `tools=`.
In an async function with an open device named `phone`, replace `PROXY_ID` with an existing ID.
Saved proxy configurations and a device's current routing are separate.
Set `MOBILERUN_API_KEY` for `Proxies()`; it does not use the saved account login.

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

## Choose a proxy

Cloud phone creation requires a Connect proxy ID, not a custom proxy URL.
Run `mobilerun proxy list` to see which proxies you can reuse. If you need a
new proxy, use the [proxy CLI](../../cli/README.md#proxy) to buy one. Choose
`--type residential`, `dedicated_residential` or `mobile`.

The first command buys a US residential proxy. To use it on an existing cloud
phone, replace `PROXY_ID` in the second command with the ID it prints:

```bash
mobilerun proxy create --country US --type residential
mobilerun proxy bind PROXY_ID DEVICE_ID
```

To apply the proxy from Python instead, pass its Connect ID to the open cloud phone:

```python
from mobilerun_core import ConnectProxyRef

await phone.set_proxy(ConnectProxyRef("PROXY_ID"))
```

| Option | Create with | Runs on |
| --- | --- | --- |
| Standard residential | `proxy create --type residential` | Cloud phone; cloud phone creation |
| Dedicated residential | `proxy create --type dedicated_residential` | Cloud phone; cloud phone creation |
| Mobile | `proxy create --type mobile` | Cloud phone; cloud phone creation |
| Existing Connect ID | `ConnectProxyRef("PROXY_ID")` / `proxy bind PROXY_ID DEVICE_ID` | Cloud phone; cloud phone creation |
| Custom SOCKS5 | `mobilerun.core.proxy.socks5_from_url(...)` | Cloud phone |
| Custom HTTP | `await phone.set_proxy(HttpProxy(...))` | Local Android ADB |

Release only unused capacity you created with `mobilerun proxy release PROXY_ID`.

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
