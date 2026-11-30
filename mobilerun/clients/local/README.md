# Local clients

Local machine adapters do not depend on core or cloud clients. `LoginStore`
binds a login path and uses private, atomic writes. `inspect_apk` reads APK
metadata using Android build-tools.

```python
from mobilerun.clients.local.login_store import LoginStore

login = LoginStore.from_settings()
signed_in = login.resolve_api_key() is not None
```

| File | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `apk.py` | APK metadata inspection |
| `login_store.py` | Login persistence and credential lookup |

Devices are provided by `AsyncDevice` / `AsyncMobilerun` from `mobilerun_core`. See [clients](../README.md).
