# clients/

**Purpose:** Framework service and account adapters.

**What belongs here / what doesn't:** Put service calls and response handling here, not CLI printing or core, agent, and feature imports.

**Contents:**

| Path | Purpose |
| --- | --- |
| `__init__.py` | Package marker. |
| `cloud/` | Cloud authentication and account access; resource adapters are in `cloud/resources/`. |
| `local/` | Private login persistence and APK metadata inspection. |

**Examples:**

Use `Device`, `LocalDevices` and `LocalSetup` from `mobilerun_core` for the public device API, including Portal setup and transport.

```python
from mobilerun.clients.cloud.resources.api_keys import ApiKeys

keys = ApiKeys(api_key="your-api-key")
```

**Depends on / used by:** Uses shared configuration, errors, and external clients; used by core, CLI, and features.

See [cloud](cloud/README.md) and [local](local/README.md).
