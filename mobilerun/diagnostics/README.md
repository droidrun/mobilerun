# Diagnostics

Framework SDK and configuration checks, plus rendering of core's Android
`DiagnosticResult` and `PortalRelease` values. Core owns ADB and Portal probes.

```sh
mobilerun doctor emulator-5554
mobilerun doctor emulator-5554 --fix --yes
```

The first command does not modify the device. `--fix` can install Portal,
change accessibility settings, or configure TCP. Interactive use prompts for
approval. Use `--yes` only if those changes are intended for the selected device.
Direct Portal HTTP targets get host checks only. For Android Portal HTTP,
use `mobilerun device ping URL` with a Portal token for a read-only reachability check.
Doctor shows the ADB executable path in debug output and distinguishes a
missing executable from an ADB server error. A working TCP forward shows
`localhost:PORT`; a missing forward warns, while a broken one fails the check.

| File | Purpose |
| --- | --- |
| `checks.py` | Check framework version/config and format core diagnostic facts. |
| `results.py` | Status and message used by the CLI renderer. |
| `versions.py` | Look up the latest framework release and compare SDK versions. |

See [CLI overview](../cli/README.md).
