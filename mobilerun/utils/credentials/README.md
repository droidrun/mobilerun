# Credential utilities

Credential masking and private file helpers, independent of providers and devices.

```python
from mobilerun.utils.credentials.masking import CredentialMasks

with CredentialMasks.scope() as masks:
    # Register only at trusted ingress, then mask a caller-owned snapshot.
    masks.register("login", "fixture-password")
    state = {"phone_state": {}, "nodes": [{"text": "fixture-password"}]}
    masks.snapshot(state)  # Replaces the text with "[secret:login]".
```

| File | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `masking.py` | Task-local credential masks for normalized snapshots |
| `private.py` | Atomic credential file replacement with owner-only permissions |

See [credential providers](../../core/credentials/README.md) and [redaction](../README.md#redacting-run-data).
