# Extensions

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/extensions/README.md)

Extensions provide reusable tools and context for operators.

`is_cloud` indicates eligibility for hosted Mobilerun scripts. `cloud_native`
indicates whether an extension can be passed to `CloudAgentOperator`. Both default
to `False` and are independent: `CloudMailbox.is_cloud` is `True`, while
`CloudMailbox.cloud_native` is `False`.

## Cloud connections

Cloud mailbox, phone number, credential and proxy extensions accept one optional
connection argument, `client`. For an explicit account, create and close the
client yourself:

```python
from mobilerun_sdk import AsyncMobilerun as AsyncCloudClient
from mobilerun.core.credentials import CloudCredentials

async with AsyncCloudClient(api_key="your-api-key", base_url="https://api.example/v1") as client:
    vault = CloudCredentials(client=client)
    try:
        entries = await vault.list()
    finally:
        await vault.close()  # does not close client
```

Without `client`, cloud extensions resolve `MOBILERUN_API_KEY` first, then the
saved account login, and close clients they create. Configure their default
URL with `MOBILERUN_CLOUD_BASE_URL`.

A `mobilerun_sdk.AsyncMobilerun` client you build yourself does not read `MOBILERUN_CLOUD_BASE_URL` or
the saved login. Pass `api_key=` and `base_url=` to it explicitly. This SDK client
is distinct from `mobilerun_core.AsyncMobilerun`, which does not accept `api_key=`.

## Build and record an extension

```python
from pathlib import Path
from mobilerun.core.extensions import Extension, function
from mobilerun.core.runs import ActionRecording
from mobilerun.macro import MacroOperator, build_macro

class Labels(Extension):
    default_name = "labels"

    @function
    async def lookup(self, name: str) -> str:
        """Return the requested label."""
        return name.upper()

async def record_and_replay(phone):
    labels = Labels()
    async with ActionRecording(phone, runs_dir=Path("runs"), extensions=[labels]) as rec:
        print(await labels.lookup("inbox"))
        rec.finish("succeeded")
    path = build_macro(rec.run_dir / "steps.jsonl", "labels-example")
    return await MacroOperator(extensions=[labels]).do(phone, str(path))
```

This prints `INBOX`, records the call, and replays it by canonical tool name.
`build_macro` publishes a new version in the configured macro directory.
Pass the same extension to an operator with `extensions=[labels]`; use
`MacroPlayer(phone, extensions=[labels])` for direct replay. `ScreenRecording`
also accepts `extensions=`. An instance can belong to only one active recorder;
concurrent runs need separate extension instances, or recording disabled on all
but one run. Do not call a recorded instance from another task during recording:
those calls are recorded into that run.

Set `requires = frozenset({"tap"})` when an extension needs a native action;
operator preflight checks it. Override async `context()` for public metadata.
The first docstring paragraph describes each tool. Arguments should be
JSON-friendly; unserializable calls cannot replay. Take vault references or
`Secret`, never raw passwords. A `Secret` argument is not written, and its call
is omitted from the macro. Returning literal `False` or raising marks the call
failed; failed calls are not replayed. Close owned resources with `await labels.close()`.

An extension exposes typed async methods and public `ContextItem` metadata.
Operators borrow explicit extension instances. Only `@function` methods become
tools; calling an undecorated method remains ordinary Python.
When a tool fails, `ToolInvocationError.code` exposes the stable cloud error
code when available (for example `payment_required`), otherwise the exception
class name. Neither the code nor the error message includes the original message.

```python
from mobilerun.core.extensions import Extension, function
from mobilerun.core.operator import Operator

def fixed_choice(lookup):
    async def inbox() -> str:
        """Return the inbox label."""
        return await lookup("inbox")

    return (inbox,)

class Labels(Extension):
    @function(to_atomic=fixed_choice)
    async def lookup(self, name: str) -> str:
        """Return the requested label."""
        return name.upper()

labels = Labels(name="labels")
(inbox,) = Operator(extensions=[labels]).tools()
assert inbox.name == "labels.inbox"
assert await inbox.invoke({}) == "INBOX"
assert await labels.lookup("archive") == "ARCHIVE"
```

- `@function` and `@function(...)` preserve the typed Python call. `name` and
  `description` default to the method name and its first docstring paragraph
  (empty without a docstring).
- `get_function_declaration(method)` returns the `@function` metadata, or `None`
  for an undeclared method, without invoking it.
- Tool parameters must be typed and callable by keyword; the result must be
  annotated. `Tool.invoke()` validates strict JSON inputs and returns a
  JSON-safe result. Use `Tool.validate_arguments(arguments)` for the same strict
  validation and typed defaults without dispatch (for example, macro preflight).
  Direct Python calls return the original typed result.
- Pass extensions to `ActionRecording` or `ScreenRecording` with `extensions=`
  to record authorized `@function` calls automatically. Both direct calls and
  tool invocations record under the canonical tool name. Atomic aliases record
  the decorated calls they make, not a separate alias row. `Extension.recorder`
  is set while the recording is active and cleared on exit.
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

| File | Purpose |
| --- | --- |
| `functions.py` | `@function` declarations and `bind_atomic` |
| `tool.py` | Tool descriptor and validated invocation |
| `helpers/compiler.py` | Ordered tool discovery, schemas, and atomic expansion |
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
