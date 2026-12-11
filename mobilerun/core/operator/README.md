# operator/

**Purpose:** Execute tasks on a `mobilerun_core.AsyncDevice` with caller-owned extensions.

**What belongs here / what doesn't:** Put the operator interface and framework operators here; local LLM implementations belong in the agents add-on.

**Contents:**

| File | Purpose |
| --- | --- |
| `__init__.py` | Operator and plugin loader exports. |
| `base.py` | Operator interface, borrowed extensions, tool compilation and context. |
| `cloud.py` | Server-side task operator. |
| `remote.py` | HTTPS decision agent operator for an existing device. |
| `helpers/plugins.py` | Lazy loader for installed operator classes. |

**Examples:**

```python
from mobilerun.core.operator.cloud import CloudAgentOperator

# Given a core cloud phone, SDK client, and cloud credentials:
# Cloud tasks may incur pay-as-you-go charges.
operator = CloudAgentOperator(client=client, extensions=[vault])
result = await operator.do(phone, "Open the inventory screen", max_steps=10)
verdict = await operator.expect(phone, "Inventory is visible", timeout=30)
```

Cloud task overage may incur pay-as-you-go charges; the API key controls access.
The operator borrows an explicitly supplied SDK client and extensions; the caller closes both.
Without a client, it opens and closes SDK clients using the configured login or
`api_key` and `base_url` constructor arguments. It streams progress,
polls for the result and attempts to stop the task on cancellation or timeout
through its bound `Tasks` adapter. Cloud tasks use only reference
inputs from supplied cloud-native extensions. Other extensions raise
`OperatorNotSupported` before any task is submitted. An optional
`on_task_started(task_id)` callback receives the submitted task ID.
An optional `on_task_warning(message)` callback receives cancellation warnings;
the operator also logs them. If submission is interrupted before an ID arrives,
check the cloud dashboard for a task that may have started.

Use `operator.do(phone, instruction, output=..., timeout=...)` for tasks and
`operator.expect(phone, condition, timeout=...)` for a structured verdict.
Both accept optional `llm_model`, `vision`, `reasoning`, and `execution_timeout`
(seconds). Unset options are omitted; the API decides defaults and limits.
`execution_timeout` controls the server run; `timeout` limits the local wait.
The local wait is extended when necessary to cover `execution_timeout` plus
`MOBILERUN_CLOUD_TASK_RESPONSE_MARGIN_SECONDS` (default 60 seconds) for the
response and final status.
For a negative verdict or a missing verdict, `expect()` raises
`ExpectationFailed` or `ExpectationInconclusive`, respectively.

Implementers override `_execute(device, ...)` and can override `check(device)`
to reject incompatible pairings before execution. `do()` calls the public
`operator.preflight(device)` first. Alternate execution paths, such as a
recording operator that calls `_execute()` directly, must call `preflight()`
before executing. It validates each extension's pairing and required device
actions, then runs the operator's own check. Cloud tasks check lifecycle and
handle identity but do not require native device actions for the remote agent.

Local implementations can use
`operator.tools()` to compile [declared extension functions](../extensions/README.md)
and `await operator.context()` to collect extension context in caller-provided
order. Cloud submission does not compile tools. For local LLM execution, use
`AgentOperator` from the separate `mobilerun-agents` package.

## Build your own operator

Implement `_execute`; callers use `do`, which checks the device and extensions first.
This minimal operator observes the screen and taps a fixed point:

```python
from mobilerun.core.operator import Operator
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.results import ExecutionResult

class TapOperator(Operator):
    async def _execute(self, device, instruction, *, output=None, max_steps=None, timeout=None):
        screen = ScreenProvider(device, extensions=self.extensions, mask=True)
        await screen.observe()
        await device.tap(10, 20)
        return ExecutionResult(success=True, answer=instruction, device=device.info().device_id)
```

Call `await TapOperator(extensions=[extension]).do(phone, "tap")` with a
caller-owned device. Compile `self.tools()` and collect `await self.context()`
to supply extension tools and context to an agent. This example ignores
`output`, `max_steps`, and `timeout`; a real agent must honor supported options.

Wrap the call in `async with ActionRecording(phone, extensions=[extension]) as rec:`
and call `rec.finish("succeeded")` after success. Import it from
`mobilerun.core.runs`. `ScreenRecording` adds screen evidence; set `mask=True`
on it independently. Masking is opt-in and not complete secret protection: see
[limits](../credentials/README.md#limits). Register the class below to expose it
to the add-on CLI.

An extension instance can be recorded by only one run at a time. Use a separate
instance for each concurrent recorded run, or disable recording on all but one.

## Installed operators

Register a concrete `Operator` subclass under `mobilerun.operators`. The class
must accept `extensions=` without any other required arguments. The loader
imports only the selected entry and does not construct it:

```python
from mobilerun.core.operator import load_operator

operator_type = load_operator("inventory")
operator = operator_type(extensions=[vault, mailbox])
```

Unknown names, invalid entries, and failed imports raise `OperatorPluginError`
from `mobilerun.errors.operator_plugins`. An unknown name lists available
operators; import failures retain the original exception as their cause.
See [add-on registration](../../addons/README.md#write-a-plugin) and
`mobilerun plugins list --check` to inspect installed entries.

## Remote agent (`remote.py`)

`RemoteAgentOperator` uses your HTTPS endpoint for decisions and executes the
chosen actions on your existing device. Only use an endpoint you trust with
both the observation data and control of the device. The endpoint may incur
charges. Pass authentication via `headers=` (values can be `Secret` objects).
Full methods are used by default; `atomic_tools=True` exposes atomic aliases instead.
Screens sent to the agent are masked by default; `mask=False` opts out. Masking
has limits and does not make an untrusted endpoint safe.
Screenshot-only devices require `mask=False` when screenshots are included.

```python
from mobilerun.core.operator import RemoteAgentOperator

operator = RemoteAgentOperator(endpoint_url, headers=headers, extensions=[vault], mask=True)
result = await operator.do(phone, "Open the inventory screen")
```

Requests include `protocol: 1` to identify this wire format.
Each decision is a JSON `POST` to the exact URL (no redirects or retries):

```json
{
  "protocol": 1,
  "run_id": "10f9fd707c0740a784e36d15fa3b33c7",
  "step": 2,
  "task": "Open the inventory screen",
  "tools": [{"name": "tap", "description": "Tap at the given screen coordinates.", "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]}}],
  "screen": {"ui_tree": "Current UI elements…", "screenshot": null, "focused_app": "example.app"},
  "context": [],
  "last_result": {"action": "tap", "ok": true, "error": null, "result": null}
}
```

Steps start at 1 with `last_result: null`. Use `include=` to omit any of
`tools`, `ui_tree`, `screenshot` or `context`. An included screenshot is a
base64 PNG string or `null` when unavailable. The UI tree is formatted text;
coordinate arguments use the displayed screen, and `tap_element` takes a
displayed `index`. `focused_app` is the package or app name, if known. Context
contains public extension entries (`source`, `kind`, `data`), not vault values.

Reply with `{"action":"tap","arguments":{"x":12,"y":34}}` (use `{}` for
no arguments) or `{"done":true,"success":true,"answer":"Inventory opened"}`.
Unknown actions and bad arguments are reported in the next `last_result`.
Successful tool results appear in `last_result.result` when JSON-serializable;
tools returning non-JSON values, including `Secret`, are reported as failed steps.
Decisions must contain
exactly the fields shown above with the indicated types; malformed decisions end
the run without dispatching an action.
Non-2xx replies end the run with the HTTP status and standard reason phrase;
response bodies are not copied into errors. A malformed decision, timeout, or
exhausted step budget also ends the run. `request_timeout` (default 30 seconds)
caps each request's wall-clock time; `run_timeout` defaults to 300 seconds and
`do(timeout=...)` overrides it for the decision loop. For
`do(output=...)` and `expect(...)`, the request also has `output_schema` and a
successful `answer` must be a string containing JSON that matches that schema.
Responses are limited to 1 MiB by default; set `max_response_bytes` or
`MOBILERUN_REMOTE_AGENT_MAX_RESPONSE_BYTES` to change the limit. Requests send
`Accept-Encoding: identity`; compressed responses are not accepted.

Owned recordings default to actions in the configured runs directory.
`full_evidence=True` saves before/after screens; `mask_recording=True` masks
those screens independently of `mask=True` for the agent. Neither masks
instructions or arbitrary tool arguments. See [masking limits](../credentials/README.md#limits).
To reuse a recording, pass an already-entered `recorder=` on the same device,
created with the same extensions. The caller owns that recorder and any
passed `client=`; the operator does not close either. `record=False` and an
enclosing recording veto suppress new rows, including on borrowed recordings.
