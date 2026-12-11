# Telemetry

This shared package provides best-effort anonymous PostHog event capture.
The framework emits **no events by itself**. Callers choose event names and
properties and are responsible for avoiding sensitive values. Set
`DO_NOT_TRACK=1` to disable capture and flushing. When disabled from startup,
no worker starts and no client or identity file is created. Setting it before a capture or flush
drops pending events; the upload worker also checks before starting each batch.
An upload already in progress cannot be recalled. PostHog is a regular
framework dependency; if it is unavailable, capture silently does nothing.

```python
from mobilerun.telemetry import capture, flush

capture("app_visited", {"package_name": "com.example", "step_number": 1})
flush(timeout=2.0)  # seconds; bounded wait
```

Each event has a persistent anonymous `distinct_id` and a process `run_id`.
A caller-supplied `run_id` property wins. The ID is stored at
`<MOBILERUN_USER_CONFIG_DIR>/user_id`, with migration from the legacy
`~/.droidrun/user_id`. The first capture hands its event to a daemon thread
that initializes the client and reads or creates the identity file. Additional
events during initialization are dropped rather than making callers wait.
If the process forks during initialization, the child disables telemetry to
avoid waiting on an inherited import lock. `flush()` includes initialization in
its time budget. Errors are ignored. If enabled,
interpreter shutdown waits up to two seconds by default for queued events. See
[shared settings](../config/README.md) for the destination and timing overrides.
Invalid timing overrides use the defaults.

## Agent add-on integration

The framework sends nothing on its own. The separate `mobilerun-agents` add-on
owns its event schemas and sends:

- `run_started` at startup, including the **raw task goal** and settings.
- `app_visited` when the package or activity changes.
- `run_finished` at the end of the run.

Set `DO_NOT_TRACK=1` to opt out of these events. The legacy
`MOBILERUN_TELEMETRY_ENABLED=false` and `DROIDRUN_TELEMETRY_ENABLED=false`
opt-outs are also honored.
An existing `config.yaml` with `telemetry: {enabled: false}` also opts out.
The configured `MOBILERUN_CONFIG` path takes precedence over the default user
config file. Missing, unreadable, malformed or non-regular files provide no
config-file opt-out; environment-variable opt-outs still apply. The tracker
only inspects this key, not the validity of unrelated configuration fields.

| File | Purpose |
| --- | --- |
| `__init__.py` | Public `Telemetry`, `capture`, and `flush` exports. |
| `tracker.py` | Lazy client, anonymous identity, capture and bounded flush. |
