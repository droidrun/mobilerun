# Extensions

An extension exposes typed async methods and public `ContextItem` metadata.
Operators borrow explicit extension instances. Only `@function` methods become
tools; calling an undecorated method remains ordinary Python.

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
  Sensitive fields are omitted from the returned model's `repr()` and `str()`.
  The model still contains the real values; do not log or serialize it. Direct
  Python calls return the original typed result.
- A synchronous `to_atomic` factory receives the bound method once per compile
  and returns an ordered iterable of named, zero-parameter async functions.
  These replace the parent in `Operator.tools()`; an empty iterable hides it.
  Use `compile_tools(extensions, expand_atomics=False)` for canonical replay.
  For a zero-argument alias that calls its parent with fixed arguments, return
  `bind_atomic(alias, {"name": "inbox"})` from the factory (`bind_atomic` is in
  `mobilerun.core.extensions`). The compiler validates the declaration
  against the parent tool. `Tool.bound_arguments` exposes a read-only JSON
  snapshot of the supplied input keys, including validation aliases, with no
  defaults added and sensitive parameters replaced by `"***"`. It is `None` for
  canonical tools and aliases without a declared binding; `Tool.is_atomic`
  distinguishes aliases even when they reuse the parent's name.
  Duplicate canonical names, duplicate visible names, and invalid expansions
  raise `ToolCompilationError`.
- Put only public references in alias names, docstrings, and closures. Declare
  sensitive inputs with `sensitive_parameters=("parameter",)`, without
  defaults or Pydantic field aliases (`alias`, `validation_alias`, or
  `serialization_alias`). Atomic tools inherit the parent's sensitivity metadata.
  Use `tool_dispatch_guard` for value-free authorization before alias and
  canonical dispatch, including typed calls; it does not grant spending permission.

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
