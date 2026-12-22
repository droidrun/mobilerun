# base/

CLI base commands and helpers.

```sh
mobilerun completion --help
```

| Files | Purpose |
| --- | --- |
| `menu.py`, `prompts.py`, `choices.py` | Menus and interactive selection; selection types live in [models/cli.py](../../models/cli.py). |
| `billing.py` | Paid command decorator; metadata lives in `mobilerun.models.billing`. |
| `checkout.py`, `safety.py` | Checkout and explicit confirmation for chargeable or destructive actions. |
| `errors.py`, `handling.py`, `render.py` | Safe errors, exit behavior and output. |
| `cleanup.py`, `run.py` | Cleanup reporting and async entry points. |
| `completion.py` | Shell completion. |

See [CLI overview](../README.md).

Required-argument prompts write to stderr, leaving JSON stdout machine-readable.
Raw SDK errors are mapped to safe framework errors before rendering, including in debug mode.
