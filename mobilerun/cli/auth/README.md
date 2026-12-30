# auth/

CLI auth commands and helpers.

## Quick example

```sh
mobilerun account status
```

`mobilerun account login --api-key KEY` validates the supplied key through the
bound cloud adapter before saving it locally.
`account status` shows the key's source (`environment` or `saved`) and, for keys
of at least eight characters, a hint such as `…a1b2`. In JSON this hint is
`api_key_hint`.

With `mobilerun account login`, follow the displayed link and code, or scan the
QR code when shown. Your approval determines whether the CLI saves a session or a
scoped API key.
For a scoped key, `mobilerun account status` shows saved permissions by resource
and the expiry time when available. Use `--json` for the original `scope` and
`expires_at` values.

`mobilerun account logout` removes the local login. An API key stays valid
until it expires or you revoke it in the dashboard.

| File | Purpose |
| --- | --- |
| `group.py` | Register the account commands. |
| `login.py` | Authenticate and save a login. |
| `logout.py` | Remove the saved login. |
| `status.py` | Show the active login source. |

See [CLI overview](../README.md).
