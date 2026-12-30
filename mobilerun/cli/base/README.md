# base/

CLI base commands and helpers.

```sh
mobilerun completion --help
```

| Files | Purpose |
| --- | --- |
| `menu.py`, `prompts.py`, `choices.py` | Menus and interactive selection. |
| `checkout.py`, `safety.py` | Checkout and explicit confirmation for chargeable or destructive actions. |
| `errors.py`, `handling.py`, `render.py` | Safe errors, exit behavior and output. |
| `cleanup.py`, `run.py` | Cleanup reporting and async entry points. |
| `vault_store.py` | The cloud credential vault for `credentials` commands: metadata listing and writes. |
| `qr.py` | Print a QR code to stderr when it fits the terminal. |
| `completion.py` | Shell completion. |

See [CLI overview](../README.md).
