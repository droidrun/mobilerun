# operator/

**Purpose:** Execute tasks on a `mobilerun_core.Device` with caller-owned extensions.

`is_cloud` indicates whether an operator or extension is eligible for hosted
Mobilerun scripts; it defaults to `False`. Extension `cloud_native` instead
indicates whether it can be passed to `CloudAgentOperator`. Pass standalone
extensions, domain objects and individual bound methods together in `extensions=[...]`.
`tools()` returns extension tools followed by non-device resource tools.
After preflight, `bound_actions(device, native_names=..., tools_supplied=...,
wait_duration=...)` binds the supported union of explicit native names and
device selections in native order. Pass whether tools were supplied, even
when empty. With native names and tools omitted, the default native actions
are available when you omit `extensions` or pass only standalone extension
instances. An explicit `extensions=[]` or any domain selection disables those
defaults. See [resources](../extensions/README.md#resources).

Use `blocked_sends()` for the canonical tool names that require host
authorization. Resource sends stay blocked when device or task grants
make the namespace ineligible for hosted execution.

A shallow copy of an operator with device-bound tools needs its own preflight.
Explicit device selections still require the original handle. The hosted cloud
operator rejects device grants and nested task managers.

**What belongs here / what doesn't:** Put the operator interface here, not concrete agent implementations.

**Contents:**

| File | Purpose |
| --- | --- |
| `__init__.py` | Operator and plugin loader exports. |
| `base.py` | Operator interface, borrowed extensions, tool compilation and context. |
| `tasks.py` | Local task collection for one device and operator. |
| `task.py` | Local execution, wait and cancellation. |
| `cloud.py` | Server-side task operator. |
| `bindings.py` | Native action grants, run facts and observations. |
| `helpers/plugins.py` | Lazy loader for installed operator classes. |

## Start a local task

The [local Tasks guide](../../../tests/demos/LOCAL_TASKS.md) runs the same task with a custom operator and an installed agent.

Pass a configured operator to `Tasks`. For example, a third-party package
can register the [TapOperator below](#build-your-own-operator) in its
`pyproject.toml` without installing `mobilerun-agents`.

```toml
[project.entry-points."mobilerun.operators"]
tap = "example_plugin:TapOperator"
```

With that package installed and an open phone, the following runs one tap.
Substituting an LLM operator may consume tokens.

```python
from mobilerun import Tasks
from mobilerun.core.operator import load_operator

operator = load_operator("tap")(extensions=[phone.tap])
tasks = Tasks(device=phone, operator=operator)
started = await tasks.run(task="tap", execution_timeout=30)
status = await started.wait()
print(status.message)
assert await tasks.get(started.id) is started
ids = [item.id async for item in tasks.list()]
```

Each call schedules `operator.do` once with the original handle and grants.
An optional `device_id` must match `phone.id`. For operators supporting
structured output, pass a Pydantic model class as `output_schema` and read
the JSON-compatible dictionary from `status.output`. Local tasks do not accept
the dictionary schemas supported by cloud tasks. The other options are
`max_steps` and `execution_timeout` in seconds.

Keep the manager, device and operator on one asyncio loop. IDs and results
live only in this manager. Finish or stop outstanding runs before closing
your device, extensions or clients. The manager borrows all of them.

Multiple callers can wait on one handle. Both `timeout` and `poll_interval`
must be finite and positive, even though local waits do not poll. A waiter
timeout raises SDK `WaitTimeoutError`. Neither that timeout nor cancelling
the waiter stops execution. Use `await started.stop()` to cancel and await cleanup. A failed
or cancelled run raises SDK `WaitFailureError` with its status in
`.response`. An execution deadline produces a failed status with
`failure_code="execution_timeout"`. Core's `wait_or_stop` returns terminal
statuses and stops execution if the waiter times out or is cancelled.

Local statuses describe only the local operator call. A plugin that raises
`TimeoutError` before the local deadline fails with `agent_failed`. For cloud
task failure codes and diagnostics, use the SDK task handle directly.

## Cloud operator

```python
from mobilerun.core.operator.cloud import CloudAgentOperator

# Given a cloud phone, an open SDK client and a framework CloudCredentials vault:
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
through its bound `Tasks` adapter. Use the same account for the vault and the task.
The existing `cloud_task_inputs()` hook supplies
package and name references in `credentials`. SDK 6.8.0 has no task `extensions`
field. Selected handles and nonempty `cloud_task_resources()` results cause
submission to fail, including when mixed with a vault. The operator never
silently discards a selected resource.

Cloud and macro operators return the class name in `ExecutionResult.device`.
Core 3 may use different class names. Use `phone.id` for the device identifier. An optional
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

PLUGIN_API_VERSION = 1

class TapOperator(Operator):
    def __init__(self, *, extensions=None):
        super().__init__(extensions=extensions)

    async def _execute(self, device, instruction, *, output=None, max_steps=None, timeout=None):
        screen = ScreenProvider(
            device, extensions=self.extensions, resources=self._resources, mask=True
        )
        await screen.observe()
        await device.tap(10, 20)
        return ExecutionResult(success=True, answer=instruction, device=type(device).__name__)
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

Register a concrete `Operator` subclass under `mobilerun.operators`. Inherit
the base constructor or accept `extensions=None` with no other required
arguments, as in `TapOperator` above. Forward the value unchanged to
`super().__init__(extensions=extensions)`. Omitting the argument preserves
default native actions. An explicit `extensions=[]` grants no defaults.
Avoid `tuple(extensions)` because `tuple(None)` raises `TypeError`, and
avoid `extensions or ()` because it turns omission into an empty selection.

The loader imports only the selected entry and checks whether its signature
binds with `extensions=None`. It never constructs the operator or checks how
the constructor handles the value. The caller creates the instance:

```python
from mobilerun.core.operator import load_operator

operator_type = load_operator("inventory")
operator = operator_type(extensions=[credential, mailbox])
```

Unknown names, invalid entries, and failed imports raise `OperatorPluginError`
from `mobilerun.errors.operator_plugins`. An unknown name lists available
operators; import failures retain the original exception as their cause.
See [add-on registration](../../addons/README.md#write-a-plugin) and
`mobilerun plugins list --check` to inspect installed entries.
