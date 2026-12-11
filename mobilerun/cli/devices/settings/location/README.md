# Location commands

Get cloud coordinates as text or JSON, set latitude/longitude on supported devices,
or reset the simulated cloud location. `set` and `reset` ask for approval unless
you pass `--yes`. Both acknowledge the selected device on success.

```sh
mobilerun device settings location set 52.52 13.40 emulator-5554
```

| Files | Purpose |
| --- | --- |
| `__init__.py` | Register the location group. |
| `get.py` | Print coordinates or JSON. |
| `set.py`, `reset.py` | Change or reset location through core. |

See [device settings](../README.md).
