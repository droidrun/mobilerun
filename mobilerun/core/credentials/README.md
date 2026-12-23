# Credentials

For local execution, pass individual Core credentials to an operator. The caller
owns the collection and the device. Only selected IDs appear in the tool schema.

## Framework vaults

The 1.0 vault extensions remain available alongside individual Core handles.
A vault exposes its inventory. Use an individual Core handle to grant only that
credential. A vault with no device can list metadata but cannot type.

```python
from mobilerun.core.credentials import FileCredentials
from mobilerun.core.runs import ScreenRecording
from mobilerun.core.screen import ScreenProvider

vault = FileCredentials("private.yaml", device=phone)
screen = ScreenProvider(phone, extensions=[vault], mask=True)
async with ScreenRecording(phone, extensions=[vault], mask=True):
    await vault.type_secret("login", package="example.app")
    snapshot = await screen.observe()
```

Framework FileCredentials holds a private file snapshot and refreshes it after
its own edits. DictCredentials and EnvCredentials also hold local values.
Pass these providers in `extensions` alongside Core `resources` to mask both
sets. Masking reads only held values. It cannot cover a value removed from
the snapshot while still visible. MacroPlayer accepts the same vault through
`extensions` and resolves recorded names before replay. Core checks the
foreground app and focused input again when typing. A scoped credential
cannot be typed into a different app. Core 3 reports missing focus as
`SecretInputRejected`. Version 1.0 reported `NoFocusedInput`.

CloudCredentials lists metadata and passes the selected handle to Core.
Core never returns the typed value to the framework. In ordinary text fields
the framework cannot identify that value or its screenshot bounds. With a
CloudCredentials provider, both screen classes reject `mask=True` before
observation. This remains a limitation for 1.0 masked cloud recordings.
Raw capture can expose values. Individual Core cloud handles retain the
password-field detection described below.

## Quick example

```python
from mobilerun_core.domains import EnvCredentials
from mobilerun.core.operator import Operator
from mobilerun.core.runs import ScreenRecording

# MOBILERUN_SECRET_login supplies a password. Focus an editable field first.
credential = await EnvCredentials().get("/login")
operator = Operator(extensions=[credential])
operator.preflight(phone)
(operation,) = operator.tools()
async with ScreenRecording(
    phone, extensions=operator.extensions, resources=[credential], mask=True
) as recorder:
    await operation.invoke({"id": credential.id, "field": "password"})
    recorder.finish("succeeded")
```

Use `DictCredentials(mapping)` for in-memory inputs or `FileCredentials(path)`
for package-scoped YAML. Import both from `mobilerun_core.domains`.
Use `[c async for c in collection.list()]` to inspect available IDs. Flat
mapping keys supply unscoped passwords. Nested mappings use package → name →
fields. Select a credential by its returned ID. Core checks the foreground app
and focused input before typing. Cloud credentials use the owner UUID from
`ref(credential).id`.

Core credentials become one tool, `credential_type_field(id, field)`, through
`Operator(extensions=...)`. Select a cloud credential by owner UUID or a file
credential by package/name. Pass a known field name from the selected credential.
Typing returns no value.

Local tools keep the selected handles. Core's `type_credential` reads the
selected field at dispatch and checks the foreground app and focused input.
A deleted cloud credential fails through Core without returning a value.

## Hosted tasks

SDK 6.8.0 has no hosted `extensions` field for selected Core handles.
For hosted tasks, use the 1.0 `CloudCredentials` extension. Its
`cloud_task_inputs()` hook supplies package and credential names from the
whole vault to the task's `credentials` field. It sends no field values.
Use this only when the task should have access to the whole inventory.

```python
from mobilerun.core.credentials import CloudCredentials
from mobilerun.core.operator.cloud import CloudAgentOperator

# Uses the configured account. Running a hosted task can incur charges.
vault = CloudCredentials()
try:
    agent = CloudAgentOperator(extensions=[vault])
    # Run the task here while the vault is open.
finally:
    await vault.close()
```

## Local files and replay

Local files must be private (`chmod 600 credentials.yaml` on POSIX). The CLI
preserves flat entries and package mappings during locked, atomic edits.
The CLI reads configured files into Core DictCredentials for replay.

Pass `resources=[credential]` to ScreenProvider and ScreenRecording.
Set `mask=True` separately on each. Pass `extensions=operator.extensions` to
the recorder and MacroPlayer for tool dispatch. New recordings store
`extensions.credential_type_field` with ID and field. Existing `vault.type_secret`
rows must resolve to one selected credential and one field before replay.
For a custom provider name, pass `legacy_credential_namespace="bank"` to
[macro replay](../../macro/README.md#legacy-credential-namespaces). The selected
name must not collide with a supplied extension. Preflight checks metadata
only. Core reads the selected field at dispatch.

## Limits

Anything your code reads from the screen yourself — screenshots, UI trees, element text — can contain secrets. That’s a known limit and sometimes what you need. Before you store, log, send or otherwise pass on screen content, make sure it contains no secrets.

- Tool arguments are recorded. Take vault references or `Secret`, never raw passwords; a `Secret` argument is never written, and that call is left out of the macro.
- Direct core `observe()` and `screenshot_bytes()` calls are not masked. This is
  intended for your own use; framework screen views and recordings mask separately.
- Dict and environment credentials supply held secrets for exact matching.
  With `mask=True`, ScreenProvider and ScreenRecording raise `ValueError`
  before capture if any supplied credential reads its value from a file.
  Masking never opens the file. For masked sessions, use a trusted mapping
  already in memory and select the same held credential for typing and masking.

  ```python
  from mobilerun_core.domains import DictCredentials
  from mobilerun.core.screen import ScreenProvider

  credential = await DictCredentials(mapping).get("com.example.shop/login")
  operator = Operator(extensions=[credential])
  operator.preflight(phone)
  screen = ScreenProvider(phone, resources=[credential], mask=True)
  ```

  Cloud credentials still support password-field detection without fetching
  a value for exact matching. With `mask=False`, screen content remains raw.
- Matching uses the exact secret string. Partial or reformatted displays in
  non-password fields are not caught.
- When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked.

## Files

| File | Purpose |
| --- | --- |
| [legacy/](legacy/README.md) | Framework 1.x vault providers |
| `base.py`, `dict.py`, `env.py`, `file.py`, `cloud.py` | Original 1.x import paths |
| `store.py` | LocalCredentialStore for private file edits and replay |
| `source.py` | Device binding and capture contract for credential extensions |
| `masking.py` | Capture checks and held values |

See [credential models](../../models/credentials.py),
[credential utilities](../../utils/credentials/README.md),
[extensions](../extensions/README.md) and [credential CLI](../../cli/README.md#credentials).
