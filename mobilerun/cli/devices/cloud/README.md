# Cloud device lifecycle

`mobilerun device cloud` creates phones and exposes status, resume, stop, reboot, rename and terminate for an
existing cloud phone. These operations use the cloud SDK without attaching to
the phone, so stopped phones can be resumed or inspected.
The CLI asks for one confirmation for every change (`--yes` in automation). Status
is read-only. Terminate permanently deletes the phone and its data.
With no ID or saved default, lifecycle commands select from cloud inventory in a
terminal, including stopped phones.

## Which command do I need?

| Goal | Command |
| --- | --- |
| Create a new phone | `create` (requires a Connect proxy; uses phone credits) |
| Check whether a phone is running | `status` |
| Start a stopped phone | `resume` (uses phone credits) |
| Restart a running phone | `reboot` (does not start a stopped phone) |
| Turn a phone off and keep its data | `stop` |
| Permanently delete a phone and its data | `terminate` |

Create requires `--proxy PROXY_ID` in non-interactive use. On a terminal,
omitting it opens a picker of existing Connect proxies. If you have none, create
one first with `mobilerun proxy create --country de`. Creation keeps the phone
after the command exits and requires confirmation or `--yes`.

Phone time uses included credits first, then prepaid credits and permitted paid overage.
The backend does not offer an included-only resume.
`--yes` approves the resume without prompting.

```sh
mobilerun device cloud create --proxy PROXY_ID --name "My phone" --yes
mobilerun device cloud status
mobilerun device cloud rename DEVICE "My phone" --yes
```

| File | Purpose |
| --- | --- |
| `create.py` | Create and keep a cloud phone. |
| `status.py` | Read status as a table or allowlisted JSON. |
| `stop.py`, `resume.py`, `reboot.py` | Control the phone's power state. |
| `rename.py` | Change the phone's display name. |
| `terminate.py` | Permanently delete a phone and its data. |

See [device selection](../base/README.md) for target and client ownership and
[Click command classes](../base/commands/README.md) for parsing and preflight.
