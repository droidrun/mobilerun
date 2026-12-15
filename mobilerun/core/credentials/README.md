# Credential extensions

List credential metadata, type a stored value into a focused field, or pass
vault references to a cloud task. Providers borrow an optional core
`AsyncDevice`; they never connect to or close it.

`CloudCredentials("com.example.app")` scopes access to one package and accepts a
caller-owned [cloud client](../extensions/README.md#cloud-connections). Create
separate providers for separate packages. The `package` argument is required.
Give each additional provider a distinct `name=`, for example
`CloudCredentials("com.other", name="vault_other")`, to avoid duplicate tools.
Use `mobilerun credentials list` to see all packages. An unknown package lists as
empty.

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
vault: `cloud_task_inputs()` returns references for credentials in the selected
package only. `CloudCredentials` owns a client it creates, but borrows an
explicitly supplied client. Close the provider when finished.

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
focused editable field. Action hooks see a masked value; a recorder registered
with `extensions=[vault]` keeps only the credential reference. Screen views and recordings are raw by default. Set `mask=True` on `ScreenProvider` or `ScreenRecording` independently to replace password and held credential values in UI tree text, descriptions and hints with `***` and black out those regions in screenshots. Pass credential providers in `extensions=`.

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
