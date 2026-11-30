# Cloud device lifecycle

`mobilerun device cloud` exposes status, resume, stop, reboot, rename and terminate for an
existing cloud phone. These operations use a core lifecycle handle without
attaching to the phone, so stopped phones can be resumed or inspected.
Core asks for one confirmation for every change (`--yes` in automation). Status
is read-only. Terminate permanently deletes the phone and its data.
Missing IDs offer the cloud-device picker on a terminal.

`resume` rejects `no_commerce` before device selection. It reads the billing
strategy once so core can warn about possible charges for minute, auto or unknown
plans. Under `included` or `paid` billing, approval authorizes that one resume,
including any charges. `--yes` does not override `no_commerce`.

```sh
mobilerun device cloud status
mobilerun device cloud rename DEVICE "My phone" --yes
```

| File | Purpose |
| --- | --- |
| `status.py` | Read status as a table or allowlisted JSON. |
| `stop.py`, `resume.py`, `reboot.py` | Control the phone's power state. |
| `rename.py` | Change the phone's display name. |
| `terminate.py` | Permanently delete a phone and its data. |

See [device selection](../base/README.md) for target and client ownership and
[Click command classes](../base/commands/README.md) for parsing and preflight.
