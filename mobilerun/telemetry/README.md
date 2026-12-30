# Telemetry

Set `DO_NOT_TRACK=1` to disable telemetry in the framework and agent add-on.
The framework sends one kind of event, `cli_device_connected`, after a
device command succeeds. This covers `device app`, `device file`, `device input`,
`device screen` and `device settings` subcommands that use a device, plus
`agent run`, `proxy bind` and `macro replay` on a device. Neither `device list`
nor `task run` reports this event. Its only device fields are:

| Property | Values |
| --- | --- |
| `platform` | `android`, `ios` or `unknown` |
| `backend` | Core's public `BackendKind` values (`cloud`, `local-android-adb`, `local-android-http`, `local-ios-http`, `visual-remote`) or null |

The CLI writes the UTC date (`YYYY-MM-DD`) to `cli_device_connected.day`
beside `user_id` before capture. Commands sharing that directory attempt
the event at most once per UTC day. A busy lock or file error skips the
event. An empty, invalid or future date is replaced. A failed delivery still
uses that day's attempt.

## Shared fields and delivery

Every event has a persistent installation UUID (`distinct_id`) stored in
`<MOBILERUN_USER_CONFIG_DIR>/user_id`, migrated from `~/.droidrun/user_id`
when available. The framework adds these properties unless the caller
supplies them:

| Property | Default |
| --- | --- |
| `run_id` | UUID shared by events in this process |
| `mobilerun_version` | Installed framework version |
| `ci` | True for `CI=true`, `1`, `yes` or `y`, ignoring case and surrounding whitespace. Otherwise false. |

The PostHog SDK also sends the event name, UUID, timestamp and options.
SDK properties vary by version and system. They include `$python_runtime`,
`$python_version`, `$os`, `$os_version`, sometimes `$os_distro`, `$is_server`,
`$geoip_disable`, `$lib` and `$lib_version`. Callers of `capture` are responsible
for keeping sensitive values out of their own events.

```python
from mobilerun.telemetry import capture, flush

capture("app_visited", {"package_name": "com.example", "step_number": 1})
flush(timeout=2.0)  # seconds; bounded wait
```

The first capture starts a daemon thread to initialize the client. The
tracker copies and queues up to 16 events including the first, dropping new
arrivals when full. It hands them to the SDK in order before startup ends.
Failed initialization, an observed opt-out or a fork discards pending events
in the affected process. A child forked during initialization disables
telemetry to avoid waiting on an inherited import lock.

Capture is best effort. Errors are ignored. Startup, handoff and upload
share one `flush` deadline. Shutdown waits up to two seconds by default,
which can add latency to the first device command of the day. See
[shared settings](../config/README.md) for destination and timing overrides.
Invalid timing overrides use the defaults.

## Agent add-on integration

The separate `mobilerun-agents` add-on owns its events and adds `agents_version`.
With the updated add-on:

- `run_started` reports `goal_length` in characters, platform, backend, settings,
  built-in tool names and a count of other tools. It omits task text and
  custom tool names.
- `app_visited` includes package and activity names when either changes.
- `run_finished` includes duration in seconds, a termination reason and,
  when applicable, the exception class name. Cancellation skips this event.
- `run_setup_failed` reports the exception class name for a failure before
  run tracking starts. Neither failure event includes the exception message.

**Add-on versions 0.2.3 and earlier, and the withdrawn 0.3.0, can still send raw task text.** Updating
the framework alone does not change those payloads.

## Opting out

With `DO_NOT_TRACK=1` set from startup, no worker starts and no identity or
day file is created. Capture, flush and the upload worker check for opt-out.
An upload already in progress cannot be recalled.

The legacy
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
| `daily.py` | Claim the UTC date for successful CLI device commands. |
| `tracker.py` | Lazy client, anonymous identity, capture and bounded flush. |
