# operator/

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/operator/README.md)

**Purpose:** Execute tasks on a `mobilerun_core.AsyncDevice` with caller-owned extensions.

`is_cloud` indicates whether an operator or extension is eligible for hosted
Mobilerun scripts; it defaults to `False`. Extension `cloud_native` instead
indicates whether it can be passed to `CloudAgentOperator`. For example,
`CloudMailbox.is_cloud` is `True`, but `CloudMailbox.cloud_native` is `False`.

**What belongs here / what doesn't:** Put the operator interface here, not concrete agent implementations.

**Contents:**

| File | Purpose |
| --- | --- |
| `__init__.py` | Operator and plugin loader exports. |
| `base.py` | Operator interface, borrowed extensions, tool compilation and context. |
| `cloud.py` | Server-side task operator. |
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

## Running agent tasks

Local LLM agents require the separate `mobilerun-agents` add-on, which is not yet
publicly published. When available and installed, it provides
`mobilerun agent run "goal"`. Local agent use does not require a Mobilerun Cloud
account; model provider charges may apply.

For hosted tasks, sign in with `mobilerun account login` or set
`MOBILERUN_API_KEY` and use a cloud phone. Tasks use included AI credits first,
then prepaid credits and permitted paid overage; phone usage may also cost money.

```sh
mobilerun task list --status running --json
```

Choose an optional [model](https://docs.mobilerun.ai/tasks#model-selection) with
`--model mobilerun/mobile-agent-fast`; add `--vision` for image interpretation.
The trajectory may contain sensitive screen data. A [Cloud routine](https://docs.mobilerun.ai/routines)
can run an agent step on a schedule; each run uses a model. In contrast,
[macro replay](../../macro/README.md) repeats recorded actions without one. See
[cloud task CLI details](../../cli/README.md#cloud-tasks).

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
order. Cloud submission does not compile tools. Local LLM execution uses
`AgentOperator` from the separate, not yet publicly published `mobilerun-agents` package.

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
