# auth/

CLI auth commands and helpers.

## Quick example

```sh
mobilerun account status
```

`mobilerun account login --api-key` validates the supplied key through the
bound cloud adapter before saving it locally.
`account status` shows the key's source (`environment` or `saved`) and, for keys
of at least eight characters, a hint such as `…a1b2`. In JSON this hint is
`api_key_hint`. Device-flow session output is unchanged.

| File | Purpose |
| --- | --- |
| `group.py` | Register the account commands. |
| `login.py` | Authenticate and save a login. |
| `logout.py` | Remove the saved login. |
| `status.py` | Show the active login source. |

See [CLI overview](../README.md).
