# Credential extensions

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/credentials/README.md)

List credential metadata, type a stored value into a focused field, or pass
vault references to a cloud task. Providers borrow an optional core
`AsyncDevice`; they never connect to or close it.

`CloudCredentials` accepts a caller-owned [cloud client](../extensions/README.md#cloud-connections).

Use `mobilerun.core.credentials.CredentialProvider` to type code that lists
metadata or requests credential typing. The base provider starts with an
empty inventory; it does not require subclasses to implement private methods
or expose secret values through the service contract.

## Quick example

```python
from mobilerun.core.credentials import FileCredentials
from mobilerun.core.extensions import compile_tools

# `phone` is a connected core AsyncDevice with a focused editable field.
vault = FileCredentials("credentials.yaml", device=phone)
try:
    await vault.type_secret("github")
    tools = compile_tools([vault])  # e.g. vault.type_secret_github()
finally:
    await vault.close()
```

Pass the same vault in `Operator(extensions=[vault])`. Tools expose metadata and
zero-argument secret-typing aliases, not values or account write operations.
Unique names keep their existing alias, such as `vault.type_secret_login`.
If the same name appears in multiple packages, each entry gets an alias:
`vault.type_secret__encoded_p<package-hex>_n<name-hex>`, or
`vault.type_secret__encoded_u_n<name-hex>` for an entry without a package.
Each hex component encodes the public name as UTF-8 bytes. The description
shows the original package and name. A recorder with `extensions=[vault]`
automatically records a packaged alias as the canonical
`vault.type_secret` call with the `name` and `package` arguments for replay.

Tool compilation is synchronous: for a cloud vault, `await vault.list()` first
to populate the cached inventory, then compile. Re-list and recompile after
mutating the vault. A cloud task needs neither local tools nor a device on the
vault: `cloud_task_inputs()` returns package/name references only.
`CloudCredentials` owns its SDK client; the bound `Vault` adapter borrows it
for requests. Close the provider when finished.

Local files must be private (`chmod 600 credentials.yaml` on POSIX). Flat
YAML/JSON dictionaries map a name to a password. Nested dictionaries map app
package → credential name → fields. `Credential.from_mapping()` converts both
forms to credential records. `EnvCredentials` uses a flat mapping from variables
with the `MOBILERUN_SECRET_` prefix by default.
Plain strings are accepted on input. In memory, field values are
`mobilerun_core.Secret` objects: their display hides the value and `json.dumps()` rejects them.
`secrets()` returns held values for framework screen masking. Cloud providers
return values fetched during the current provider session.

`type_secret(name, *, package=None, field=None, unscoped=False)` selects the password or sole
field by default. Specify `package` for duplicate names and `field` for another
field. Use `unscoped=True` to select an entry without a package.
`vault.device` exposes the bound handle read-only, or `None` if unbound.
Typing requires `device=` and reports failures as `ToolInvocationError`; listing
still works without a device. Overrides of `type_secret` must use `@function`
to stay discoverable as tools and record automatically.
The provider uses the device's protected `type_secret` action, which requires a
focused editable field and an Android Portal backend; not every phone supports it. Action hooks see a masked value; a recorder registered
with `extensions=[vault]` keeps only the credential reference. Screen views and recordings are raw by default. Set `mask=True` on `ScreenProvider` or `ScreenRecording` independently to replace password and held credential values in UI tree text, descriptions and hints with `***` and black out those regions in screenshots. Pass credential providers in `extensions=`.

For a masked screen view, pass the vault and close it when finished:

```python
from mobilerun.core.credentials import FileCredentials
from mobilerun.core.screen import ScreenProvider

vault = FileCredentials("credentials.yaml", device=phone)
try:
    snapshot = await ScreenProvider(phone, extensions=[vault], mask=True).observe(screenshot=True)
finally:
    await vault.close()
```

For hosted tasks, save a cloud credential with `mobilerun credentials save com.example.shop login`. Hosted tasks may incur AI charges. The agent receives vault references, not local file or environment values:

```python
from mobilerun.core.credentials import CloudCredentials
from mobilerun.core.operator.cloud import CloudAgentOperator

vault = CloudCredentials()
try:
    agent = CloudAgentOperator(extensions=[vault])
    await agent.do(phone, "Sign in to the Shop app")
finally:
    await vault.close()
```

## Limits

Anything your code reads from the screen yourself — screenshots, UI trees, element text — can contain secrets. That’s a known limit and sometimes what you need. Before you store, log, send or otherwise pass on screen content, make sure it contains no secrets.

- Tool arguments are recorded. Take vault references or `Secret`, never raw passwords; a `Secret` argument is never written, and that call is left out of the macro.
- Direct core `observe()` and `screenshot_bytes()` calls are not masked. This is
  intended for your own use; framework screen views and recordings mask separately.
- `CloudCredentials` supplies only values fetched during this provider session.
  An unfetched value has not been typed through that provider.
- Matching uses the exact secret string. Partial or reformatted displays in
  non-password fields are not caught.
- When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked.

## Files

| File | Purpose |
| --- | --- |
| `base.py` | Metadata, atomic tool expansion and credential input |
| `dict.py`, `env.py`, `file.py` | Local stores; files use atomic private writes |
| `cloud.py` | Cached Cloud and 1Password vault entries and cloud-task references |

See [credential models](../../models/credentials.py),
[credential utilities](../../utils/credentials/README.md),
[extensions](../extensions/README.md) and [credential CLI](../../cli/README.md#credentials).
