# Device discovery and connection

`discover_devices()` fetches descriptors for listings and pickers without
connecting or creating resources. The command target picker can include
configured Portal routes and retains the selected backend for that command.

| File | Purpose |
| --- | --- |
| `adb.py` | Detect a missing ADB executable and provide setup guidance |
| `default.py` | Resolve explicit, environment, and saved targets; save or clear the default |
| `device.py` | Pick a device and connect using its backend |
| `discovery.py` | List local ADB and configured Portal routes, plus authenticated cloud inventory |
| `telemetry.py` | When enabled, report platform and backend after a successful device command, at most once per UTC day |

See [device CLI utilities](../README.md).
