# Extensions

Extensions provide reusable tools and context for operators.

Use `is_resource(item)` from `mobilerun.core.extensions` to recognize
extension instances, domain objects, bound domain methods, named resource grants,
and proxy apply partials. Use `is_credential(item)` to identify a Core credential, credential
collection or bound method of either without reading values. The operator validates which methods and proxy grants can be selected.

`is_cloud` indicates eligibility for hosted Mobilerun scripts. `cloud_native`
indicates whether an extension can be passed to `CloudAgentOperator`. Both default
to `False` and are independent.

## Resources

Pass the domain objects or bound methods the agent may use to the operator.
See [Local agent](../../../README.md#local-agent) for how the selection affects
standard phone actions.
Only async interface methods with JSON-scalar inputs required from the agent
become tools. The operator supplies an injected device. Optional non-scalar
parameters keep their defaults. A bound method grants only that operation.
The caller owns the handles. Neither close methods nor host file uploads
are available, even when passed as bound methods.

```python
from mobilerun.core.operator import Operator

operator = Operator(tools=[mailbox.wait_for_otp, phone.tap])
operator.preflight(phone)
actions = list(operator.bound_actions(
    phone, native_names=None, wait_duration=1.0
))
assert [action.name for action in actions] == ["tap"]  # On a phone supporting tap
tools = {tool.name: tool for tool in operator.tools()}
code = await tools["mailbox_wait_for_otp"].invoke({"id": mailbox.id})
```

A device selects supported native actions through `bound_actions`. A bound device
method selects only that action. Use the same handle for selection, preflight
and binding. Screen reads, direct secret input, and other methods outside the
native action set cannot be selected this way. Device actions use native
names such as `tap`. There are no generic `device_*` resource tools.

A mailbox grants `mailbox_wait_for_otp` (optional sender, 120 seconds by
default, returns the code string) and `mailbox_messages` (metadata only).
A credential grants `credential_type_field`. The chosen credential's known
field names limit what you can pass as `field`. Run operator preflight on the
target device before directly invoking this tool. It checks foreground and
focus through core and never returns a value. Context contains only public
metadata such as field names. Record mailbox waits as
`extensions.mailbox_wait_for_otp` and set an explicit timeout if needed.

Use `operator.extensions` for both `ActionRecording` and `MacroPlayer`.
When resources are supplied, this includes the reserved `extensions`
namespace. Agents see short names such as `credential_type_field`.
Guards and recordings use `extensions.credential_type_field`. Run preflight
on the target device before replaying a credential step.

Passing an SDK task manager or its bound `run` method grants `tasks_run`.
It takes only `task` and returns the new task ID. Preflight on the cloud device
that should run the task. The first preflight pins the operator to that device
handle. To run tasks on another device, preflight a shallow copy
(`copy.copy(operator)`) or a new operator on the new handle. Explicit device
grants still require the original handle, so replace those grants in a new
operator when switching devices. Core resolves the ID at dispatch. Passing a local
device or a target argument fails before submission. Replay uses that same
preflighted handle and rejects old rows containing a target. A collection
has no resource ID, so pass only one task manager. Running a task can
consume device time and LLM tokens.

### Tool methods and named grants

`tool_methods()` takes a Core domain class and returns a tuple of the
unprefixed method names that the Framework compiles as tools for that domain.
Devices and domains with no resource tools raise `TypeError`.

For local operators, pass `(resource, method_name)` to select a single tool,
including operations that have no bound method on the resource. Pass a method
name from `tool_methods()` as the second item.

```python
from mobilerun_core import Mailbox
from mobilerun.core.extensions import tool_methods
from mobilerun.core.operator import Operator

assert tool_methods(Mailbox) == ("wait_for_otp", "messages")
operator = Operator(tools=[(mailbox, "messages"), (number, "wait_for_code")])
```

## Mailboxes

Use the [mailbox CLI](../../cli/README.md#mailbox) to provision an inbox.
Core's `Mailboxes.create()` is disabled. Creation can cost money.

| Option | CLI | What it does |
| --- | --- | --- |
| Included first | `mailbox create --plan included` | Uses included quota, then rents. |
| Included only | `mailbox create --plan included_only` | Uses included quota; never rents. |
| Rent | `mailbox create --plan rent` | Always rents. |
| Existing ID | `mailbox status MAILBOX_ID` | Inspect a mailbox before binding it. |

Omitting the plan uses the server default. The [Framework mailbox
adapter](../../clients/cloud/resources/README.md#mailbox-checkout) raises
`PaymentRequired` by default when checkout is needed.

```bash
mobilerun mailbox create
mobilerun mailbox status MAILBOX_ID
mobilerun mailbox code MAILBOX_ID
```

Use the ID returned by `mailbox create` to check the address and wait for a verification code. Keep codes out of logs.

For a local operator, select a mailbox or just its code lookup method.
Set `MOBILERUN_API_KEY` for `Mailboxes()` and use the operator while the collection is open.

```python
from mobilerun_core import Mailboxes
from mobilerun.core.operator import Operator

async with Mailboxes() as mailboxes:
    mailbox = await mailboxes.get("MAILBOX_ID")
    code = (await mailbox.wait_for_otp(sender="Example")).code
    agent = Operator(tools=[mailbox])  # Code lookup and message metadata
    limited = Operator(tools=[mailbox.wait_for_otp])  # Code lookup only
```

Closing the collection does not release the mailbox. Run `mobilerun mailbox release MAILBOX_ID`
only for an inbox you created for this example.

## Cloud task extensions

Hosted tasks accept Core cloud credentials in `tools=` or from a cloud-native
extension's `cloud_task_resources()`. Only package and name references are
submitted. Other resource types and local operations fail before submission.
See [hosted tasks](../credentials/README.md#hosted-tasks).

## Cloud connections

Pass SDK [numbers](../phone_number/README.md) and [Connect proxies](../proxy/README.md)
through `tools=` on local operators. A number grants `phone_number_messages`
and `phone_number_wait_for_code`. Sending stays blocked in mixed selections.
A proxy grants only cached account `proxy_status`. Import `apply_proxy` from
`mobilerun.core.proxy` and select `apply_proxy(proxy)` to grant only
`proxy_apply` for that ID on the preflight device. To grant both tools, select both forms.
Number reads, including later pages, polls and replay, stay on the selected ID.
If you change a proxy handle’s ID, its status tool rejects the call. Copying an
operator that needs a device rejects changed grant IDs. Create a new operator
to select different resources.

Keep a borrowed SDK client open until the last operation completes. When you
pass `client=`, the framework ignores `api_key=` and `base_url=` overrides and
warns if you supplied either. Configure the client directly.

```python
from mobilerun_core import Credentials
from mobilerun_core.domains.cloud import CloudClient
from mobilerun.core.operator import Operator

async with CloudClient() as client, Credentials(client=client) as credentials:
    login = await credentials.get(credential_id)
    operator = Operator(tools=[login])
    operator.preflight(phone)
    # Use the local operator while the client is open.
```

Without `client`, framework cloud account helpers resolve `MOBILERUN_API_KEY` first, then the
saved account login, and close clients they create. Configure their default
URL with `MOBILERUN_CLOUD_BASE_URL`.

A caller-owned `CloudClient` does not read `MOBILERUN_CLOUD_BASE_URL` or
the saved login. Pass `api_key=` and `base_url=` to it explicitly.

## Build and record an extension

```python
from pathlib import Path
from mobilerun.core.extensions import Extension, tool
from mobilerun.core.runs import ActionRecording
from mobilerun.macro import MacroOperator, build_macro

class Labels(Extension):
    default_name = "labels"

    @tool
    async def lookup(self, name: str) -> str:
        """Return the requested label."""
        return name.upper()

async def record_and_replay(phone):
    labels = Labels()
    async with ActionRecording(phone, runs_dir=Path("runs")) as rec:
        print(await labels.lookup("inbox"))
        rec.finish("succeeded")
    path = build_macro(rec.run_dir / "steps.jsonl", "labels-example")
    return await MacroOperator(tools=[labels]).do(phone, str(path))
```

This prints `INBOX`, records the call, and replays it by canonical tool name.
`build_macro` publishes a new version in the configured macro directory.
Pass the same extension to an operator with `tools=[labels]`; use
`MacroPlayer(phone, extensions=[labels])` for direct replay. Recorders cover
extension calls in the current task and its children. Pass `extensions=` to
record only those instances. Supply credentials for screen masking with
`resources=` and enable `mask=True` on `ScreenRecording`.

Set `requires = frozenset({"tap"})` when an extension needs a native action;
operator preflight checks it. Override async `context()` for public metadata.
The first docstring paragraph describes each tool. Arguments should be
JSON-friendly; unserializable calls cannot replay. Take vault references or
`Secret`, never raw passwords. A `Secret` argument is not written, and its call
is omitted from the macro. Returning literal `False` or raising marks the call
failed; failed calls are not replayed. Close owned resources with `await labels.close()`.

An extension exposes typed async methods and public `ContextItem` metadata.
Operators borrow explicit extension instances. Only `@tool` methods become
tools; calling an undecorated method remains ordinary Python.
When a tool fails, `ToolInvocationError.code` exposes the stable cloud error
code when available (for example `payment_required`), otherwise the exception
class name. Neither the code nor the error message includes the original message.

```python
from mobilerun.core.extensions import Extension, tool
from mobilerun.core.operator import Operator

def fixed_choice(lookup):
    async def inbox() -> str:
        """Return the inbox label."""
        return await lookup("inbox")

    return (inbox,)

class Labels(Extension):
    @tool(to_atomic=fixed_choice)
    async def lookup(self, name: str) -> str:
        """Return the requested label."""
        return name.upper()

labels = Labels(name="labels")
(inbox,) = Operator(tools=[labels]).tools()
assert inbox.name == "labels.inbox"
assert await inbox.invoke({}) == "INBOX"
assert await labels.lookup("archive") == "ARCHIVE"
```

- `@tool` and `@tool(...)` preserve the typed Python call. `name` and
  `description` default to the method name and its first docstring paragraph
  (empty without a docstring).
- `get_function_declaration(method)` returns the `@tool` metadata, or `None`
  for an undeclared method, without invoking it.
- Tool parameters must be typed and callable by keyword; the result must be
  annotated. `Tool.invoke()` validates strict JSON inputs and returns a
  JSON-safe result. Use `Tool.validate_arguments(arguments)` for the same strict
  validation and typed defaults without dispatch (for example, macro preflight).
  Direct Python calls return the original typed result.
- `ActionRecording` and `ScreenRecording` record authorized `@tool` calls
  under the canonical tool name. Atomic aliases record the decorated calls they
  make. `Extension.recorder` returns the innermost matching active recorder
  in the current task.
  Tool arguments are recorded. Take vault references or `Secret`, never raw passwords;
  a `Secret` argument is never written, and that call is left out of the macro.
- A synchronous `to_atomic` factory receives the bound method once per compile
  and returns an ordered iterable of named, zero-parameter async functions.
  These replace the parent in `Operator.tools()`; an empty iterable hides it.
  Use `compile_tools(extensions, expand_atomics=False)` for canonical replay.
  For a zero-argument alias that calls its parent with fixed arguments, return
  `bind_atomic(alias, {"name": "inbox"})` from the factory (`bind_atomic` is in
  `mobilerun.core.extensions`). The compiler validates the declaration
  against the parent tool. `Tool.bound_arguments` exposes a read-only JSON
  snapshot of the supplied input keys, including validation aliases, with no
  defaults added. It is `None` for
  canonical tools and aliases without a declared binding; `Tool.is_atomic`
  distinguishes aliases even when they reuse the parent's name.
  Duplicate canonical names, duplicate visible names, and invalid expansions
  raise `ToolCompilationError`.
- Put only public references in alias names, docstrings, and closures. Use
  `tool_dispatch_guard` for value-free authorization before alias and canonical
  dispatch, including typed calls; it does not grant spending permission.

`compile_tools` finds `@tool` functions on the extension's classes and on the
extension instance itself.

### Log tool dispatch

`tool_hooks` observes extension, bound native and local tools in the current
task and its children. The async callbacks receive a `ToolCall` before execution
and a `ToolEvent` after execution. Local callers can use
`await run_tool(ToolCall(name, name, arguments, "local"), invoke)`, where
`invoke` is an async callable that takes no arguments.
Arguments, result and exception are original values and can contain secrets.

```python
import logging

from mobilerun.core.extensions import ToolEvent, tool_hooks

async def log_outcome(event: ToolEvent) -> None:
    logging.info("Tool %s finished", event.call.name)

async with tool_hooks(after=log_outcome):
    await labels.lookup("inbox")
```

| File | Purpose |
| --- | --- |
| `functions.py` | `@tool` declarations and `bind_atomic` |
| `tool.py` | Tool descriptor and validated invocation |
| `helpers/compiler.py` | Ordered tool discovery, schemas, and atomic expansion |
| `resources.py` | Selected domain methods as tools and context |
| `helpers/resource_interface.py` | Reads a core interface: kind, async functions, properties |
| `base.py` | Extension name, context, lifecycle, and pairing |

Call `await extension.close()` to release resources owned by the extension.
An extension that needs a phone receives it explicitly; the operator does not
attach or close borrowed extensions. See [operators](../operator/README.md) for
composition and context.

Declare the native device actions an extension needs in `requires`.
`check_bind(device, *, native=True)` validates the pairing without binding or
acting on the device. Overrides must accept `native` and call
`super().check_bind(device, native=native)` to retain base validation.
Cloud task operators pass `native=False`: skip checks for native device
actions, but still reject closed extensions and invalid device pairings.
