# Timezone commands

Get the cloud phone's IANA timezone, or set a valid timezone on supported backends.
Use `Europe/Berlin`, for example. `set` asks for approval unless you pass `--yes` and
reports the value and selected device on success.

```sh
mobilerun device settings timezone get
```

| Files | Purpose |
| --- | --- |
| `__init__.py` | Register the timezone group. |
| `get.py` | Print the timezone from core. |
| `set.py` | Change the timezone through core. |

See [device settings](../README.md).
