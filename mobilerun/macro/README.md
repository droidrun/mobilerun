# Macros

`__main__.py` invokes the macro CLI for `python -m mobilerun.macro`.

Build a replayable macro from a device [run](../core/runs/README.md). Each
successful selected action becomes a JSONL row stamped `schema_version: 3`,
with its original step ID, core arguments, the time the action was recorded
(`started_at`), and any before/after screen guards. The timestamp is for
reading only: replay ignores it and keeps its own delay. Finish times, actors,
results, errors, and evidence files are not part of the macro. Failed actions and successful actions outside the replay vocabulary are
omitted; unknown actions in saved macros still fail replay validation.
Rows with unserializable arguments are also omitted, with a warning listing their
step IDs. Argument values are not included in the warning.
Review omissions before replaying a routine. Build with `step_ids=` to select only the
actions you intend to replay.

```python
from pathlib import Path

from mobilerun_core import Device

from mobilerun.macro import MacroOperator, build_macro

path = build_macro(Path("/path/to/run/steps.jsonl"), "open-settings")

async def replay(device: Device):
    return await MacroOperator().do(device, str(path))
```

Names and directories load the latest numeric version. Pass an exact file to
pin a version. For example, `open-settings` can load `v10.jsonl` while
`macros/open-settings/v9.jsonl` still pins version 9. Publishing never replaces
an existing version. Older or unstamped recordings require re-recording; schema 2
may contain placeholders that cannot be distinguished from literal input.

```json
{"schema_version":3,"i":3,"action":"swipe","args":{"x1":10,"y1":20,"x2":90,"y2":20,"ms":300}}
```

By default the macro store is `<MOBILERUN_USER_CONFIG_DIR>/macros`.
Set `MOBILERUN_MACRO_DIRECTORY` to change it, or use `mobilerun macro path` to
find its current location. Set `MOBILERUN_MACRO_DELAY` for the delay between
replayed actions. The replay delay, guard timeout, similarity
threshold and polling interval default to 1 second, 5 seconds, 0.85 and 0.5
seconds, respectively. Explicit `MacroPlayer` options take precedence over the
corresponding `MOBILERUN_MACRO_*` settings.

The player uses recorded coordinates, even if an element moves. It does not
open, wrap, or close the device. A step with no guard skips that check; a
present guard requires screen evidence. `MacroMismatch` identifies the
original row and failing phase (`before`, `action`, or `after`), including after
credential input.

Replay validates the entire file, including rows outside the requested slice,
before observing or acting on the phone. A missing extension raises
`MacroMissingExtension` during preflight unless a `run_step` handler was
supplied. With a handler, the error is raised by the playback callable for the
step that needs the extension so the handler can decide how to proceed.
Only `tap`, `swipe`, `drag`, `type`,
`key`, `start_app`, `stop_app`, and `wait` are executable native verbs. Tools
are resolved by canonical name from `MacroOperator(tools=[...])`.
For credentials use `MacroOperator(tools=[credential])` or preflight the
operator on the replay device and pass `extensions=operator.extensions` and
`resources=[credential]` to MacroPlayer. Only selected credentials can
resolve old `vault.type_secret` and current `extensions.credential_type_field`
rows. A missing or ambiguous field fails preflight. To record the replay itself,
enter a recorder with the same extension instances before playing the macro.
Literal `type` arguments replay as recorded. Review recordings before sharing them.

### Legacy credential namespaces

The default provider name for old recordings is `vault`. If a trusted recording
used a custom provider such as `bank.type_secret`, select that single namespace
explicitly on `MacroOperator` or `MacroPlayer`.

```python
operator = MacroOperator(
    macro_file=path, tools=[credential], legacy_credential_namespace="bank"
)
await operator.do(phone, "Replay login")
```

This replaces the default for this replay. Other missing extensions stay
unresolved. A collision with a supplied extension or an ambiguous credential
stops preflight before any action. Authorization uses the selected
`extensions.credential_type_field` tool. Re-recording preserves the original
provider name and arguments.

`run_replay()` loads configured credentials when you omit `extensions` or
supply only standalone `Extension` instances. It appends credentials after
those instances. Pass `extensions=[]` or select any domain object or bound
method to suppress configured credentials.

`run_replay()` and the agent replay handoff ask for consent if the selected
rows may send paid SMS. In Python, pass `yes=True` for unattended replay;
without it, replay refuses before opening the device if it cannot prompt.
The [CLI](cli/README.md) (`--yes` or `-y`) checks before device selection and
uses the same pinned rows for replay. A dry run never prompts. The API key determines access. If you use `MacroPlayer` or an operator
directly, you are responsible for obtaining consent before replaying paid actions.

| File | Responsibility |
| --- | --- |
| `builder.py`, `models.py` | Build, version and load typed macro rows |
| `replay_actions.py`, `player.py`, `errors.py` | Allow-list, preflight, guarded replay, and failures |
| `operator.py` | Run a macro through the shared device operator interface |
| `settings.py`, `utils.py` | Replay defaults, fingerprint matching and logging |
| `cli/` | List and replay macros from the terminal |

## Agent-assisted replay

With the `mobilerun-agents` add-on, a configured model and a saved macro
named `checkout`, run the following on a connected device. Repair requires
a recorded after fingerprint and may consume LLM tokens.

```sh
mobilerun macro replay checkout --on-mismatch agent --mask --mask-recording
```

Both flags require `--on-mismatch agent`. Use `--mask` to hide password fields
and vault values in UI text and screenshots sent to the model. Use
`--mask-recording` to mask them in the recording. A dry run skips the agent.
