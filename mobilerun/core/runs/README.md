# runs/

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/runs/README.md)

Record an existing core phone without wrapping its device methods or taking
ownership of its connection.

For a cloud device, set [`MOBILERUN_API_KEY`](https://docs.mobilerun.ai/api-keys)
and `MOBILERUN_BASE_URL=https://api.mobilerun.ai/v1` in the environment. A saved
CLI login alone does not configure a bare `AsyncMobilerun` connection.

If an action argument cannot be serialized, the run keeps the row and lists its
name in `unserializable_args`. A warning names the action and argument names,
not their values. Macro building omits these rows and warns about their step IDs.
Failed `tap_element` rows omit the original element, which can contain sensitive
screen text; successful taps record coordinates instead.

```python
from pathlib import Path

from mobilerun_core import AsyncMobilerun
from mobilerun.core.runs import ActionRecording, ScreenRecording

async with AsyncMobilerun() as run:
    phone = await run.connect("DEVICE_ID")
    async with ActionRecording(phone, runs_dir=Path("runs")) as rec:
        await phone.tap(10, 20)
        rec.finish("succeeded")

    async with ScreenRecording(phone, runs_dir=Path("runs")) as rec:
        await phone.key("home")
        rec.finish("succeeded")
    print(rec.run_dir)  # Use run_dir / "steps.jsonl" to build a macro.
```

`ActionRecording` installs exclusive core action hooks and writes action rows.
`ScreenRecording` adds fresh UI state and PNG evidence before
and after each action; ordinary reads generate no rows. Post-action capture uses an
unrecorded host timer set by `MOBILERUN_RUN_SETTLE_SECONDS` (`0` disables it).
Persisted screen guards redact detected password values and credentials supplied
via `extensions=`, even when `mask=False` leaves the screen files unmasked.
Supply the same credential providers when replaying the macro.

Drive each device from only one task at a time while recording. Core does not
queue actions; concurrent actions can interleave. Hooks must not call device
actions, which would trigger the hooks again. Unhooked reads such as `observe()`
and `screenshot_bytes()` are fine.

Use `rec.device` to access the same phone and `rec.run_dir` for the prospective
artifact path; see [building a macro](../../macro/README.md). The run starts on the first write or on `rec.start_run()`.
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

Pass the same extension instances to the recorder and the caller:

```python
async with ActionRecording(phone, extensions=[vault]) as rec:
    await vault.type_secret("login")
    rec.finish("succeeded")
```

Authorized `@function` calls, invoked directly or through a tool, produce one
`extension_call` row. Nested tool calls and actions on the recorder's phone
are folded into that row. The recorder keeps literal `False` as a failed
outcome, not other response payloads. An extension can belong to only one
active recorder and is detached on context exit. Await all spawned work inside
the tool call and do not interleave unrelated phone actions with it.
Arguments are snapshotted as JSON before dispatch, including enum values and
Pydantic models. Failed rows keep the snapshot for audit, but macro
building only includes successful, replayable rows.
Unsupported argument values are omitted instead of blocking the tool call;
such rows are not replayable.

Tool arguments are recorded. Take vault references or `Secret`, never raw passwords; a `Secret` argument is never written, and that call is left out of the macro.

`recording_scope(enabled=False)` suppresses rows in the current task and its
children. A nested scope cannot lift an ancestor's veto. `recording_scope(by="agent")`
overrides attribution. `rec.collect_steps()` collects committed row indices from
the current context and children awaited within it.

Screen views and recordings are raw by default. Set `mask=True` on `ScreenProvider` or `ScreenRecording` independently to replace password and held credential values in UI tree text, descriptions and hints with `***` and black out those regions in screenshots. Pass credential providers in `extensions=`.
When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked.
See [credential masking limits](../credentials/README.md#limits).

Anything your code reads from the screen yourself — screenshots, UI trees, element text — can contain secrets. That’s a known limit and sometimes what you need. Before you store, log, send or otherwise pass on screen content, make sure it contains no secrets. See [Limits](../credentials/README.md#limits).

Each row has `schema_version: 3`, `i`, `action`, `args`, UTC `started_at` and
`finished_at`, `ok`, `result`, `error`, `by`, `before`, `after`, `note`, `target`,
and `screens`. `action` and argument names follow core's public signatures.
Successful element taps are recorded as coordinate taps at the native point
that was tapped, so macros replay that point. Errors are names, not exception
messages. Action arguments are recorded as supplied when JSON-serializable.
Old runs must be re-recorded for macro building. Screen evidence is linked as
`screens/<i>.<before|after>.{json,png}`. **Recordings and screen evidence may
contain credentials or codes.** Do not record sensitive sessions.

| File | Purpose |
| --- | --- |
| `recording.py` | Action hooks and extension recording scopes |
| `outcome.py` | Capture literal tool failure without keeping the tool response |
| `screen.py` | Screen recording |
| `evidence.py` | Capture and write normalized native UI evidence and original PNGs |
| `writer.py` | Append JSONL rows, publish run metadata and collect committed step IDs |
| [`utils/recording/policy.py`](../../utils/recording/policy.py) | Task-local recording vetoes and attribution |
| `__init__.py` | Public run API |

`RunWriter` takes a factory for the initial `RunRecord` and accepts caller-built
rows. Each append advances
`step_index` only after the row is written;
`finish()` atomically replaces `run.json`. Runs cannot be resumed and are not
crash-durable. See [run values](../../models/recording.py).
