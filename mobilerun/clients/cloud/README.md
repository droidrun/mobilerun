# Cloud clients

Framework cloud clients handle authentication, API key validation, checkout and
signed transfers. Use `AsyncMobilerun` from `mobilerun_core` for resource and
device operations.

| Package | Purpose |
| --- | --- |
| [resources/](resources/README.md) | Validate API keys. |
| [billing/](billing/README.md) | Handle checkout and activation without buying twice. |
| [transport/](transport/README.md) | Resolve authentication, map errors and fetch signed artifacts. |

## App library

`run.workspace.upload_app(path)` inspects the APK with Android build-tools
`aapt`, hashes it and uploads it. Put `aapt` on `PATH` or set `ANDROID_HOME` or
`ANDROID_SDK_ROOT` to an SDK with build-tools installed.

```python
from mobilerun_core import AsyncMobilerun

async with AsyncMobilerun() as run:
    app = await run.workspace.upload_app("counter.apk")
```

See [clients](../README.md) and [framework core](../../core/README.md).
