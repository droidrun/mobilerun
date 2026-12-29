# Credential utilities

Private file helpers and credential selection checks.

```python
from pathlib import Path

from mobilerun.utils.credentials.private import private_credential_writer

with private_credential_writer(Path("credentials.json")) as stream:
    stream.write("{}\n")
```

| File | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `resources.py` | Identify credential handles, collections and bound methods without I/O |
| `private.py` | Atomic credential file replacement with owner-only permissions |

See [credential providers](../../core/credentials/README.md).
