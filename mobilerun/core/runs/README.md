# runs/

Record an existing core phone without wrapping its device methods or taking
ownership of its connection.

```python
from pathlib import Path

from mobilerun.core.runs import ActionRecording, ScreenRecording

async with ActionRecording(phone, runs_dir=Path("runs")) as rec:
    await phone.tap(10, 20)
    rec.finish("succeeded")

async with ScreenRecording(phone, runs_dir=Path("runs")) as rec:
    await phone.key("home")
    rec.finish("succeeded")
```

`ActionRecording` installs exclusive core action hooks and writes action rows.
`ScreenRecording` adds fresh UI state and original PNG bytes before
and after each action; ordinary reads generate no rows. Post-action capture uses an
unrecorded host timer set by `MOBILERUN_RUN_SETTLE_SECONDS` (`0` disables it).

Drive each device from only one task at a time while recording. Core does not
queue actions; concurrent actions can interleave. Hooks must not call device
actions, which would trigger the hooks again. Unhooked reads such as `observe()`
and `screenshot_bytes()` are fine.

Use `rec.device` to access the same phone and `rec.run_dir` for the prospective
artifact path. The run starts on the first write or on `rec.start_run()`.
`finish(status)` finalizes the run and stops writing. Exit removes the hooks but
does not close the phone. Await actions before finishing or closing the device;
closing does not wait for in-flight actions. A cancelled action may not produce
a row. Unfinished runs that have started become `failed` on an uncaught error
or `cancelled` on cancellation or normal exit without an explicit status.

To create a custom mode, subclass `ActionRecording` and override
`async def after_action(self, device, event)`. Call `await
super().after_action(device, event)` to keep standard rows. A post-hook error
can mean the action already happened. Do not retry it. For a custom sink
failure, catch core's `ActionHookError` and finalize with `rec.finish("failed")`.

Operators and add-ons can use `async with rec.extension_call(name, args) as
outcome` around a validated, authorized tool invocation. Call
`outcome.set_result(value)`; only literal `False` is kept, not the response
payload. Nested actions on this recorder's phone are grouped into the tool row.
Await all spawned work before leaving the scope and do not interleave unrelated
phone actions with it. Mask declared sensitive parameters before passing args
and register newly learned values with `rec.redactor` before the scope exits.
Arguments are snapshotted as JSON before dispatch, including enum values and
Pydantic models. Failed rows keep the redacted snapshot for audit, but macro
building only includes successful, replayable rows.
Unsupported argument values are masked instead of blocking the tool call;
masked rows are not replayable.

`recording_scope(enabled=False)` suppresses rows in the current task and its
children. A nested scope cannot lift an ancestor's veto. `recording_scope(by="agent")`
overrides attribution. `rec.collect_steps()` collects committed row indices from
the current context and children awaited within it.

Each row has `schema_version: 2`, `i`, `action`, `args`, UTC `started_at` and
`finished_at`, `ok`, `result`, `error`, `by`, `before`, `after`, `note`, `target`,
and `screens`. `action` and argument names follow core's public signatures.
Successful element taps are recorded as coordinate taps at the native point
that was tapped, so macros replay that point. Errors are names, not exception
messages. Opaque action arguments, including `set_clipboard(value)`, are masked.
Mailbox and phone-number verification readers register their codes with each
recording active in the reader's task context. Later actions mask matching
arguments as `***`; macro building skips those rows.
Old runs must be re-recorded for macro building. Screen evidence is linked as
`screens/<i>.<before|after>.{json,png}`. JSON is redacted, but **PNGs may contain
credentials or codes**. Use action-only recording when capturing pixels is not
appropriate.

| File | Purpose |
| --- | --- |
| `recording.py` | Action hooks and extension recording scopes |
| `outcome.py` | Capture literal tool failure without keeping the tool response |
| `screen.py` | Screen recording |
| `evidence.py` | Capture and write normalized, redacted native UI evidence and original PNGs |
| `writer.py` | Append JSONL rows, publish run metadata and collect committed step IDs |
| [`utils/recording/policy.py`](../../utils/recording/policy.py) | Task-local recording vetoes and attribution |
| `__init__.py` | Public run API |

`RunWriter` takes a factory for the initial `RunRecord` and accepts caller-built
rows. Those callers must redact values themselves. Each append advances
`step_index` only after the row is written;
`finish()` atomically replaces `run.json`. Runs cannot be resumed and are not
crash-durable. See [run values](../../models/recording.py).
