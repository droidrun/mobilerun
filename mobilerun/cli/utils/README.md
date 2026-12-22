# Device CLI utilities

Shared device command helpers. For example, `display_label()` shows a Portal
URL's origin without its credentials, path, query, or fragment.
ADB address patterns and Android backend names live in shared settings.

| File or folder | Purpose |
| --- | --- |
| `approval.py` | Confirm a device change before the core call; refuse non-interactively without `--yes` |
| `coordinates.py` | Prompt for a coordinate when omitted |
| `labels.py` | Format a device ID safely for display |
| `targets.py` | Classify device targets and validate ADB addresses |
| [connection/](connection/README.md) | Discover and connect to devices; save the default |
| [prompts/](prompts/README.md) | Ask for command operands and transfer sources |

See the [device commands](../devices/README.md).
