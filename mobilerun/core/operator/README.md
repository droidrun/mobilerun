# operator/

**Purpose:** Execute tasks on a `mobilerun_core.Device` with caller-owned extensions.

`is_cloud` indicates whether an operator or extension is eligible for hosted
Mobilerun scripts; it defaults to `False`. Extension `cloud_native` instead
indicates whether it can be passed to `CloudAgentOperator`. Pass standalone
extensions, domain objects and individual bound methods together in `tools=[...]`.

The read-only `selection` property preserves the original objects and order in
a tuple. Omission and `None` give `None`. An empty list or tuple gives `()`.
The read-only `resources` tuple excludes `Extension` instances. Both properties
borrow the original objects, including bound methods.
`tools()` returns extension tools followed by non-device resource tools.
After preflight, `bound_actions(device, native_names=..., wait_duration=...)`
binds the supported union of explicit native names and device selections
in native order. With `native_names=None`, see [Local agent](../../../README.md#local-agent)
for how the selection affects standard actions.

Use `blocked_sends()` for the canonical tool names that require host
authorization. Resource sends stay blocked when device or task grants
make the namespace ineligible for hosted execution.

A shallow copy of an operator with device-bound tools needs its own preflight.
Explicit device selections still require the original handle. The hosted cloud
operator rejects device grants and nested task managers. It also raises
`OperatorNotSupported` before submission for an explicit empty selection.
Omit `tools` or pass `None` to use hosted defaults.

**What belongs here / what doesn't:** Put the operator interface here, not concrete agent implementations.

**Contents:**

| File | Purpose |
| --- | --- |
| `__init__.py` | Operator and plugin loader exports. |
| `base.py` | Operator interface, borrowed extensions, tool compilation and context. |
| `tasks.py` | Local task collection for one device and operator. |
| `task.py` | Local execution, wait and cancellation. |
| `app_task.py` | Take turns on one phone while other apps process requests. |
| `cloud.py` | Server-side task operator. |
| `bindings.py` | Native action grants, run facts and observations. |
| `helpers/plugins.py` | Load installed operator classes and construct operators. |

## Start a local task

The [local Tasks guide](../../../tests/demos/LOCAL_TASKS.md) runs the same task with a custom operator and an installed agent.

Start a task with `started = await agent.run(device=phone, task="tap")`, then
call `await started.wait()`. The interface is `Operator`.
Use `Tasks(device=phone, agent=agent)` to run multiple tasks and look up their
handles by ID. Your own `Operator` subclass also goes in `agent=`.

For example, a third-party package can register the
[TapOperator below](#build-your-own-operator) in its
`pyproject.toml` without installing `mobilerun-agents`.

```toml
[project.entry-points."mobilerun.operators"]
tap = "example_plugin:TapOperator"
```

With that package installed and an open phone, the following runs one tap.
Substituting an LLM operator may consume tokens.

```python
from mobilerun import Tasks
from mobilerun.core.operator import create_operator, load_operator

agent = create_operator(load_operator("tap"), [phone.tap])
tasks = Tasks(device=phone, agent=agent)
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
`.response`. The error reads `Local task failed: <status.message>` for failures
or `Local task was cancelled` for cancellation. On failure, `status.message`
contains the operator's unsuccessful answer, the text of a Framework
`MobilerunError`, or the class name of any other exception. An execution deadline
sets the message to `Execution deadline expired` and produces a failed status with
`failure_code="execution_timeout"`. Core's `wait_or_stop` returns terminal
statuses and stops execution if the waiter times out or is cancelled.

Local statuses describe only the local operator call. A plugin that raises
`TimeoutError` before the local deadline fails with `agent_failed`. For cloud
task failure codes and diagnostics, use the SDK task handle directly.

## Limit and stop a local agent

[Install the add-on and set a default model](../../../README.md#local-agent) before running this example. The configured model may consume LLM tokens.

Pass your functions directly without a decorator. This example gives the agent a function to look up an order and limits phone actions to tapping and typing. Use the same open async phone when you select actions and run the task:

```python
from mobilerun_agents import MobilerunAgent

async def lookup_order(email: str) -> str:
    """Find the newest order for an email address."""
    return "A-17"

agent = MobilerunAgent(tools=[lookup_order, phone.tap, phone.type])
task = await agent.run(device=phone, task="Look up the newest order for qa@example.com", max_steps=10)
result = await task.wait()
print(result.message)
```

- `max_steps=10` limits agent steps, not elapsed time. Use `execution_timeout=` for a deadline in seconds.
- Functions and resources alone leave all standard phone actions enabled. Naming `phone.tap` and `phone.type` limits phone actions to those two. Pass the whole `phone` to grant all actions, or `native_names=()` to disable native actions when none are selected.
- To add an open mailbox, use `tools=[lookup_order, phone.tap, phone.type, mailbox]`. Keep the collection open until the run ends.
- To cancel a running task, call `await task.stop()` instead of waiting for it to finish. Cancelling `task.wait()` alone does not stop the agent.

The Framework command `mobilerun agent run` replaces `mobilerun run`.
Inspect operators without a phone using `mobilerun plugins list` and
`mobilerun agent run --help`. The default operator is `agent`. The
[echo plugin](../../addons/README.md#add-options-to-an-installed-operator)
works without `mobilerun-agents`. Put `--operator NAME` before plugin options:
the CLI selects the operator first and can otherwise mistake a plugin value
such as `-d` for a device option.

Each operator controls masking. Check its help before sending sensitive data.
Use `--no-record` to disable recording. The CLI prints the answer or failure
reason, plus the step count and recording path when available. Success goes
to stdout (exit 0), failure to stderr (exit 1). Ctrl-C exits with code 130.

## Check one app while another works

Use `AppTask.run_all` on a phone that your code controls exclusively. For
example, start a build in a test app and use the waiting time to read another
app's status. The build must continue when its app leaves the foreground.
These example identifiers and labels belong to hypothetical test apps.

```python
from mobilerun.core.operator import AppTask


async def check_build(phone):
    async def start_build(device, screen):
        buttons = screen.find_nodes(text="Start build 42")
        if len(buttons) != 1:
            raise RuntimeError("Expected one start button for build 42")
        await device.tap_element(buttons[0])

    async def read_status(device, screen):
        if not screen.find_nodes(text="Service healthy"):
            raise RuntimeError("Service health not confirmed")

    def build_ready(screen):
        if screen.find_nodes(text="Build 42 failed"):
            raise RuntimeError("Build 42 failed")
        return bool(screen.find_nodes(text="Build 42 succeeded"))

    await AppTask.run_all(
        phone,
        [
            AppTask(
                app_id="com.example.build",
                start=start_build,
                ready=build_ready,
                check_after=5,
            ),
            AppTask(app_id="com.example.status", start=read_status),
        ],
        timeout=60,
    )
```

Each app gets one short `start(device, screen)` call. Raise on failure. To
use an operator inside it, await the call and check its result before
returning. A callback must finish all foreground work before yielding.
Do not leave another task driving the device. Operator calls can incur fees.

The first check is due `check_after` seconds after the start returns. If the
status read takes three seconds, only two seconds remain before a five-second
check. A synchronous `ready(screen)` returns `True` on success or `False`
to schedule another check after the same interval. Match the exact job in the
fresh UI tree. An old result or the app's home page can belong to the right
package. Waiting again on a completed `LocalTask` only reads its saved result.
At most one due check runs before each unstarted job. After all starts, the
earliest due check runs first, with submission order breaking ties.

The caller authorizes bringing each listed app to the foreground. Use one
job per app and a backend that reports the foreground package or bundle ID.
Display labels alone are insufficient. A switch
calls `start_app`, then checks a new observation before dispatch. This does
not restore a particular page. A slow switch, a missing identifier or an
unexpected app between turns stops the group. Cancel the run before taking
over the phone. There is no lock against unrelated callers or detection of
manual navigation within the same app.

The timeout covers the whole group, including switches and callbacks. Errors
and cancellation propagate and discard pending checks. Work already started
by an app may still finish. Nothing is persisted, and the caller owns the
phone throughout.

## Cloud operator

Hosted tasks can incur charges. Use one account for the cloud phone, the
credential and the task. This example selects one login by its owner UUID.
Set `MOBILERUN_API_KEY` for `Credentials()`; it does not use the saved account login.

```python
from mobilerun_core import Credentials
from mobilerun.core.operator import CloudAgentOperator

async def sign_in(phone, credential_id):
    async with Credentials() as credentials:
        login = await credentials.get(credential_id)
        agent = CloudAgentOperator(tools=[login])
        return await agent.do(phone, "Sign in to the Shop app")
```

The request groups selected names by package in `credentials`. Local credentials,
other resource kinds and operations fail before submission.

The operator borrows an explicitly supplied SDK client and extensions; the caller closes both.
Without a client, it opens and closes SDK clients using the configured login or
`api_key` and `base_url` constructor arguments. It streams progress,
polls for the result and attempts to stop the task on cancellation or timeout
through its bound `Tasks` adapter.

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
`execution_timeout` controls the server run; `timeout` limits the local wait
(`MOBILERUN_CLOUD_TASK_TIMEOUT_SECONDS`, default 1800 seconds).
The local wait is extended when necessary to cover `execution_timeout` plus
`MOBILERUN_CLOUD_TASK_RESPONSE_MARGIN_SECONDS` (default 60 seconds) for the
response and final status.
For a negative verdict or a missing verdict, `expect()` raises
`ExpectationFailed` or `ExpectationInconclusive`, respectively.

For example, on an [open async cloud phone](../PHONES.md#async-connections):

```python
from mobilerun.core.operator import CloudAgentOperator

agent = CloudAgentOperator()
result = await agent.do(phone, "Open Settings and turn on dark mode")
print(result.success, result.answer)
await agent.expect(phone, "Dark mode is on")
```

In the [CLI](../../cli/README.md#cloud-tasks), choose a [task model](https://docs.mobilerun.ai/tasks#model-selection)
with `--model mobilerun/mobile-agent-fast` or add `--vision` for images.
To repeat a task on a schedule, add it to a [Cloud routine](https://docs.mobilerun.ai/routines).
An agent step uses a model on each run. [Macro replay](../../macro/README.md) repeats actions without one.

Override `check(device)` to reject incompatible pairings during preflight.
Local preflight validates extension pairings and required device actions,
runs the operator's check and binds resources. Cloud tasks check lifecycle and
handle identity but do not require native device actions for the remote agent.

Local implementations can use
`operator.tools()` to compile [declared extension functions](../extensions/README.md)
and `await operator.context()` to collect extension context in caller-provided
order. Cloud submission does not compile tools. For local LLM execution, use
`MobilerunAgent` from the separate `mobilerun-agents` package.

## Build your own operator

Callers use the public `do()` method. The supported hook for subclass
implementations is `_execute()`. The inherited `do()` calls
`self.preflight(device)` before invoking that hook.

If you override `do()` to accept extra options, use `await super().do(...)`
or call `self.preflight(device)` before executing the task. Any path that
calls `_execute()` directly must run preflight first.

This minimal operator observes the screen and taps a fixed point:

```python
from mobilerun.core.operator import Operator
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.results import ExecutionResult

PLUGIN_API_VERSION = 1

class TapOperator(Operator):
    def __init__(self, *, tools=None):
        super().__init__(tools=tools)

    async def _execute(self, device, instruction, *, output=None, max_steps=None, timeout=None):
        screen = ScreenProvider(
            device, resources=self.resources, mask=True
        )
        await screen.observe()
        await device.tap(10, 20)
        return ExecutionResult(success=True, answer=instruction, device=type(device).__name__)
```

Call `await TapOperator(tools=[extension]).do(phone, "tap")` with a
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

The Framework runs an installed operator directly. After installing the
[echo example](../../addons/README.md#add-options-to-an-installed-operator),
inspect its flags with `mobilerun agent run --operator echo --help`.
The default operator name is `agent`. Without a matching
`mobilerun.operator_cli` entry the CLI passes an empty selection to
`create_operator`, or `None` for `CloudAgentOperator` subclasses to preserve
hosted defaults. A matching entry supplies its own construction context.

Register a concrete `Operator` subclass under `mobilerun.operators`. Inherit
the base constructor or name the parameter `tools` with no other required
arguments, as in `TapOperator` above. Forward the value unchanged with
`super().__init__(tools=tools)` to preserve the distinction between an omitted
and an empty selection. The loader checks that the constructor accepts `tools=None`.

```python
from mobilerun.core.operator import create_operator, load_operator

operator_type = load_operator("inventory")
operator = create_operator(operator_type, tools=[])
```

Unknown names, invalid entries, and failed imports raise `OperatorPluginError`
from `mobilerun.errors.operator_plugins`. An unknown name lists available
operators; import failures retain the original exception as their cause.
See [add-on registration](../../addons/README.md#write-a-plugin) and
`mobilerun plugins list --check` to inspect installed entries.
