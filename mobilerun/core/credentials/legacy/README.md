# Framework 1.x vault providers

Use the original [credentials package](../README.md) for public imports.
The package and its submodules export the same classes.

```python
from mobilerun.core.credentials import DictCredentials

vault = DictCredentials(mapping, device=phone)
await vault.type_secret("login")
```

| File | Purpose |
| --- | --- |
| `base.py` | CredentialProvider, field selection and tool names |
| `dict.py`, `env.py` | Local vault snapshots |
| `file.py` | FileCredentials snapshot backed by the shared store |
| `cloud.py` | Cloud metadata, task references and writes |

## Removal in a breaking release

Under `mobilerun/core/credentials/`, remove the provider imports and names
from `__init__.py`, then remove `legacy/` and the sibling compatibility
modules `base.py`, `cloud.py`, `dict.py`, `env.py` and `file.py`.
Migrate callers of `file.LocalCredentialStore` to `store.LocalCredentialStore`
first. Keep `store.py` and the model and error exports.

With the last vault gone, remove `source.py` and the provider-only branches
in `masking.py` and `mobilerun/macro/player.py`. Remove the provider checks
from `mobilerun/core/screen/provider.py` and `mobilerun/core/runs/screen.py`.
Keep masking for Core resources and replay of historical `vault.type_secret`
selectors against selected Core credentials, including custom namespaces.

Hosted tasks still require the package and name references supplied by
`CloudCredentials.cloud_task_inputs()`. Replace that path before retiring
the cloud provider. Individual Core handles grant a different selection.
