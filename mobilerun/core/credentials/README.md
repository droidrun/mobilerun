# Local credentials

`DictCredentials`, `EnvCredentials` and `FileCredentials` are local implementations
of core's `Credentials` resource. Construct them directly and pass the device at
use time. Values are held as `mobilerun_core.Secret` and are sent through the
native device secret-input action, not ordinary text input.

```python
from mobilerun.core.credentials import FileCredentials

# phone is a connected AsyncDevice with a focused editable field.
vault = FileCredentials("credentials.yaml")
try:
    await vault.type_secret(phone, "github")
finally:
    await vault.aclose()
```

`await vault.lookup("github", field="email")` returns a `Secret`. Without a
field, lookup selects `password`, or the only populated field. Missing or
ambiguous names and fields fail without showing values. If a name occurs in
multiple packages, pass `package="app.name"` to select a package or
`package=None` to select an unscoped entry. Omitting `package` searches all
packages. Subclasses can override
`lookup` for a custom provider.

`vault.credential_names` is a read-only tuple of names in storage order, with
one entry per credential. File writes refresh the tuple.
`vault.entries` returns core `CredentialEntry` metadata with names and populated
field names and package names, never values. Unscoped entries have package `None`.

Flat mappings associate a name with a password; nested mappings associate a
package with names and fields. Environment variables use the
`MOBILERUN_SECRET_` prefix by default. Local YAML or JSON files must be private
(`chmod 600` on POSIX); file writes are atomic and owner-only. File providers
also offer `save`, `update`, and `delete` for local edits.

A secret's representation is redacted, but callers that explicitly reveal it or
read screenshots and UI trees must protect those values themselves.

## Files

| File | Purpose |
| --- | --- |
| `dict.py` | In-memory credential lookup |
| `env.py` | Environment-backed credentials |
| `file.py` | Private file-backed credentials and writes |

See [credential models](../../models/credentials.py) and
[credential utilities](../../utils/credentials/README.md).
