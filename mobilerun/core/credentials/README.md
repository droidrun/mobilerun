# Credentials

For local execution, pass individual Core credentials to an operator. The caller
owns the collection and the device. Only selected IDs appear in the tool schema.

## Quick example

Run inside an async function with an open device named `phone`.

```python
from mobilerun_core.domains import EnvCredentials
from mobilerun.core.operator import Operator
from mobilerun.core.runs import ScreenRecording

# MOBILERUN_SECRET_login supplies a password. Focus an editable field first.
credential = await EnvCredentials().get("/login")
operator = Operator(tools=[credential])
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
`Operator(tools=...)`. Select a cloud credential by owner UUID or a file
credential by package/name. Pass a known field name from the selected credential.
Typing returns no value.

Local tools keep the selected handles. Core's `type_credential` reads the
selected field at dispatch and checks the foreground app and focused input.
A deleted cloud credential fails through Core without returning a value.

## Credential sources

| Source | Class / CLI | Works with | When to pick |
| --- | --- | --- | --- |
| Cloud vault | `tools=[login]` / `credentials save` | Hosted tasks | Vault references. |
| Private local file | `FileCredentials` / `credentials save --local` | Local typing via Android Portal | Credentials stored in a private file. |
| Environment variables | `EnvCredentials` / `MOBILERUN_SECRET_` variables | Local typing via Android Portal | Credentials supplied by the environment. |

## Hosted tasks

Save a login with `mobilerun credentials save com.example.shop login`.
The hosted agent receives a vault reference, not the password.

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

## Local files and replay

Use `mobilerun credentials save --local` for a private YAML or JSON file,
or `EnvCredentials` for `MOBILERUN_SECRET_` variables. With Android Portal,
focus an editable field in the target app before typing. Core refuses to type
if the foreground app is unknown or doesn't match a package-scoped credential.

```python
from mobilerun_core.domains import FileCredentials, type_credential

login = await FileCredentials("credentials.yaml").get("com.example.shop/login")
await type_credential(phone, login, "password")
```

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

To mask a screen before sending it to a model, pass the same in-memory credential you use for typing. This example reads `MOBILERUN_SECRET_login` from the environment and masks its value in the screen view:

```python
from mobilerun_core.domains import EnvCredentials
from mobilerun.core.screen import ScreenProvider

login = await EnvCredentials().get("/login")
screen = ScreenProvider(phone, resources=[login], mask=True)
snapshot = await screen.observe(screenshot=True)
```

Direct `phone.screenshot()` on a blocking connection returns the raw screen.
Cloud values are private, so masking cannot match them in ordinary text fields.

Anything your code reads from the screen yourself — screenshots, UI trees, element text — can contain secrets. That’s a known limit and sometimes what you need. Before you store, log, send or otherwise pass on screen content, make sure it contains no secrets.

- Tool arguments are recorded. Take vault references or `Secret`, never raw passwords; a `Secret` argument is never written, and that call is left out of the macro.
- Direct core `observe()` and `screenshot_bytes()` calls are not masked. This is
  intended for your own use; framework screen views and recordings mask separately.
- With `mask=True`, `ScreenProvider` and `ScreenRecording` need credential
  values in memory for exact matching. They reject file and cloud credentials
  before capture, including collections and bound methods. Masking never reads
  a file or fetches a cloud value. Use the same held credential from
  `DictCredentials` or `EnvCredentials` for typing and masking. With
  `mask=False`, file and cloud credentials work and screen content stays raw.
- Matching uses the exact secret string. Partial or reformatted displays in
  non-password fields are not caught.
- When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked.

## Files

| File | Purpose |
| --- | --- |
| `store.py` | LocalCredentialStore for private file edits and replay |

See [credential models](../../models/credentials.py),
[credential utilities](../../utils/credentials/README.md),
[extensions](../extensions/README.md) and [credential CLI](../../cli/README.md#credentials).
