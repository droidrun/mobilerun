# Local clients

Local machine adapters do not depend on core or cloud clients. `LoginStore`
binds a login path and uses private, atomic writes. It keeps the permissions and expiry returned with a scoped API key.

```python
from mobilerun.clients.local.login_store import LoginStore

login = LoginStore.from_settings()
has_api_key = login.resolve_api_key() is not None  # Presence, not validity.
```

| File | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `login_store.py` | Login persistence and credential lookup |

Devices are provided by `Device`, `LocalDevices` and `LocalSetup` from `mobilerun_core`. See [clients](../README.md).
