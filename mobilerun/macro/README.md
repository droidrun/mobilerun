# Macros

`__main__.py` invokes the macro CLI for `python -m mobilerun.macro`.

Build a replayable macro from a device [run](../core/runs/README.md). Each
successful selected action becomes a JSONL row stamped `schema_version: 2`,
with its original step ID, core arguments, the time the action was recorded
(`started_at`), and any before/after screen guards. The timestamp is for
reading only: replay ignores it and keeps its own delay. Finish times, actors,
results, errors, and evidence files are not part of the macro. Failed actions and successful actions outside the replay vocabulary are
omitted; unknown actions in saved macros still fail replay validation.
Opaque/redacted actions are omitted, except a bare secret
mask is retained so replay cannot silently skip the credential entry. Review
omissions before replaying a routine. Build with `step_ids=` to select only the
actions you intend to replay.

```python
from pathlib import Path

from mobilerun_core import AsyncDevice

from mobilerun.macro import MacroOperator, build_macro

path = build_macro(Path("/path/to/run/steps.jsonl"), "open-settings")

async def replay(device: AsyncDevice):
    return await MacroOperator().do(device, str(path))
```

Names and directories load the latest numeric version. Pass an exact file to
pin a version. For example, `open-settings` can load `v10.jsonl` while
`macros/open-settings/v9.jsonl` still pins version 9. Publishing never replaces
an existing version. Unstamped JSONL runs and macros from the previous release
still load. Portable actions are translated in memory without rewriting the
files. Older `macro.json` recordings still require re-recording.

```json
{"schema_version":2,"i":3,"action":"swipe","args":{"x1":10,"y1":20,"x2":90,"y2":20,"ms":300}}
```

By default the macro store is `<MOBILERUN_USER_CONFIG_DIR>/macros`.
Set `MOBILERUN_MACRO_DIRECTORY` to change it, or use `mobilerun macro path` to
find its current location. The replay delay, guard timeout, similarity
threshold and polling interval default to 1 second, 5 seconds, 0.85 and 0.5
seconds, respectively. Explicit `MacroPlayer` options take precedence over the
corresponding `MOBILERUN_MACRO_*` settings.

The player uses recorded coordinates, even if an element moves. It does not
open, wrap, or close the device. A step with no guard skips that check; a
present guard requires screen evidence. `MacroMismatch` identifies the
original row and failing phase (`before`, `action`, or `after`). If credential
masks are active or the player or its recorder has seen sensitive input, replay
raises `MacroHandoffRefused` instead. This `MacroError` carries only the
original `step_index` and `phase`, not the row or observed screen.

Replay validates the entire file, including rows outside the requested slice,
before observing or acting on the phone. Only `tap`, `swipe`, `drag`, `type`,
`key`, `start_app`, `stop_app`, and `wait` are executable native verbs. Tools
are resolved by canonical name from `MacroOperator(extensions=[...])`. For
example, record `vault.type_secret` with `{"name":"login"}` as an extension
call and supply the corresponding credentials extension constructed with the
exact device handle used for replay. A missing or different handle is rejected
before any steps run. The row keeps the name, not the value. A bare `type_secret`
row is masked and has no lookup reference; re-record it using the extension.
Protected credentials and masked literal arguments do not execute.

`run_replay()` and the agent replay handoff ask for consent if the selected
rows may send paid SMS. In Python, pass `yes=True` for unattended replay;
without it, replay refuses before opening the device if it cannot prompt.
The [CLI](cli/README.md) (`--yes` or `-y`) checks before device selection and
uses the same pinned rows for replay. A dry run never prompts. Consent does
not override billing restrictions. If you use `MacroPlayer` or an operator
directly, you are responsible for obtaining consent before replaying paid actions.

| File | Responsibility |
| --- | --- |
| `builder.py`, `models.py` | Build, version and load typed macro rows |
| `replay_actions.py`, `player.py`, `errors.py` | Allow-list, preflight, guarded replay, and failures |
| `operator.py` | Run a macro through the shared device operator interface |
| `settings.py`, `utils.py` | Replay defaults, fingerprint matching and logging |
| `cli/` | List and replay macros from the terminal |

Agent-assisted repair belongs to the separate `mobilerun_agents` add-on.
