# Credential extensions

List credential metadata, type a stored value into a focused field, or pass
vault references to a cloud task. Providers borrow an optional core
`AsyncDevice`; they never connect to or close it.

Use `mobilerun.interfaces.Credentials` to type code that lists metadata or
requests protected typing. The built-in `CredentialProvider` starts with an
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
shows the original package and name. Record a packaged alias as the canonical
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

`type_secret(name, *, package=None, field=None)` selects the password or sole
field by default. Specify `package` for duplicate names and `field` for another
field. `vault.device` exposes the bound handle read-only, or `None` if unbound.
Missing `device=` raises `CredentialDeviceRequired`; listing still works.
Core checks fresh editable focus and types once without humanization. Direct
Python calls preserve `NoFocusedInput`, `FocusUnknown`, and
`SecretInputRejected`; no retry is attempted. An app or OS can still change
focus between the check and the write.

`CredentialPolicy` preserves host approval and pre-mask rules. The typing scope
masks logging during the operation. Direct typing registers the value in all
active recordings in the current task context so later action arguments are
masked. Use `CredentialMasks.scope(redactor=recorder.redactor)` from
`mobilerun.utils.credentials.masking` when you also need normalized snapshot
masks for replay. This does not redact screenshot pixels.

## Files

| File | Purpose |
| --- | --- |
| `base.py` | Metadata, atomic tool expansion and protected input |
| `dict.py`, `env.py`, `file.py` | Local stores; files use atomic private writes |
| `cloud.py` | Cached Cloud and 1Password vault entries and cloud-task references |

See [credential models](../../models/credentials.py),
[credential utilities](../../utils/credentials/README.md),
[extensions](../extensions/README.md) and [credential CLI](../../cli/README.md#credentials).
