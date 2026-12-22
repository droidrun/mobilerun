# clients/

**Purpose:** Framework service and account adapters.

**What belongs here / what doesn't:** Put service calls and response handling here, not CLI printing or core, agent, and feature imports.

**Contents:**

| Path | Purpose |
| --- | --- |
| `__init__.py` | Package marker. |
| `cloud/` | Cloud authentication, billing and account access; API key access is in `cloud/resources/api_keys`. |
| `github.py` | Latest framework release lookup. |
| `local/` | Private login persistence and APK metadata inspection. |

**Examples:**

Use `AsyncDevice` / `AsyncMobilerun` from `mobilerun_core` for the public device API, including Portal setup and transport.
Access cloud resources through the `run.*` namespaces on `AsyncMobilerun`.

```python
from mobilerun.clients.cloud.resources.api_keys import ApiKeys

keys = ApiKeys(api_key="your-api-key")
```

**Depends on / used by:** Uses shared configuration, errors, and external clients; used by core, CLI, and features.

See [cloud](cloud/README.md) and [local](local/README.md).
