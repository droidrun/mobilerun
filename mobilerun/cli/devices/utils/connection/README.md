# Device discovery and connection

`discover_devices()` fetches descriptors for listings and pickers without
connecting or creating resources. Pickers can include configured Portal
routes. They retain the selected backend when connecting.

| File | Purpose |
| --- | --- |
| `adb.py` | Detect a missing ADB executable and provide setup guidance |
| `default.py` | Resolve explicit, environment, and saved targets; save or clear the default |
| `device.py` | Pick a device and connect using its backend |
| `discovery.py` | List Android ADB and authenticated cloud inventory |
| `telemetry.py` | Report the platform and backend after a device command succeeds |

See [device CLI utilities](../README.md).
