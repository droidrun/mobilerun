# proxy/

Manage account-level Connect products and bind a selected Connect ID to a cloud
phone. `proxy status ID` describes an account product, not a phone's binding.

```sh
mobilerun proxy list --included --json
mobilerun proxy status PROXY_ID
mobilerun proxy bind PROXY_ID DEVICE_ID --yes
mobilerun proxy bind PROXY_ID DEVICE_ID --force --yes
```

`bind` selects the cloud phone first, then asks for a proxy if you left out its
ID. Core asks for approval even for the first bind (`--yes` in automation).
If the phone already has an active proxy, also confirm replacement
interactively or pass `--force`.
`--yes` alone never authorizes replacement. Closing the CLI's borrowed connection
leaves the phone and its proxy configured.

`proxy buy --country de` **can incur charges** and requires consent. If
`--billing no_commerce` blocks a purchase, confirming the upgrade or passing
`--yes` authorizes one retry with paid billing.
`proxy release ID...` requires consent and can disconnect phones using those
proxies. Buy, bind, list, status and release support `--json`; progress goes to
stderr. `proxy included` is the menu shortcut for `proxy list --included`.

| File | Purpose |
| --- | --- |
| `group.py` | Connect account commands and explicit device binding |

See the [proxy extension](../../core/proxy/README.md).
