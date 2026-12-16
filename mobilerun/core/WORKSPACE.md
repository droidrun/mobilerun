# Workspace assets

<!-- Keep these links. Translations will automatically update with the README. -->
[Deutsch](https://zdoc.app/de/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md) | [Español](https://zdoc.app/es/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md) | [Français](https://zdoc.app/fr/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md) | [日本語](https://zdoc.app/ja/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md) | [한국어](https://zdoc.app/ko/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md) | [Português](https://zdoc.app/pt/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md) | [Русский](https://zdoc.app/ru/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md) | [中文](https://zdoc.app/zh/droidrun/mobilerun/blob/main/mobilerun/core/WORKSPACE.md)

`Workspace` manages account-wide files and apps, independently of a phone.
Create a `Workspace` to bind the account settings once. Operations
that transfer to or from a phone take a `mobilerun_core.AsyncDevice`.

## Quick example

These operations use a cloud account; uploaded storage or other resources may incur charges. APK upload requires Android Build Tools (`aapt`) on `PATH`. Use a dedicated test package and avoid concurrent uploads of it: upload can update an existing workspace app.

```python
from pathlib import Path
import re
import subprocess

from mobilerun import Workspace

# Use an existing core AsyncDevice as `device`.
workspace = Workspace()
info = await workspace.info()  # owner_id, user_id, auth_method, optional api_key_id
file = await workspace.upload_file("photo.jpg")
copy = None
try:
    files = await workspace.list_files()
    path = await workspace.download_file(file.id, ".")
    await workspace.push_file(file, device, "/sdcard/Download/photo.jpg")
    # Set scan_media=True for Android media indexing after the push.
    copy = await workspace.pull_file(device, "/sdcard/Download/photo.jpg")
finally:
    # Delete only the files this example created.
    if copy is not None:
        await workspace.delete_file(copy.id)
    await workspace.delete_file(file.id)

badging = subprocess.check_output(["aapt", "dump", "badging", "counter.apk"], text=True)
match = re.search(r"^package: name='([^']+)'", badging, re.MULTILINE)
if not match or match.group(1) != "com.example.dedicatedtest":
    raise RuntimeError("Expected the dedicated test APK")
if any(app.identity.app_id == match.group(1) for app in await workspace.list_apps()):
    raise RuntimeError("Test package already exists; do not overwrite it")
app = await workspace.upload_app("counter.apk")
try:
    installed = await device.install_app(app.identity)
    # Local phones can install the file directly instead:
    # await device.install_app(Path("counter.apk"))
finally:
    await workspace.delete_app(app.resource_id)  # Only the newly uploaded app.
```

Use `app.resource_id` for workspace operations. `app.identity.app_id` is the
Android package name or iOS bundle ID used on the device.

The constructor accepts `api_key=` and `base_url=` overrides.
Credentials default to `MOBILERUN_API_KEY`, then saved login. Workspace storage
is metered; the API key controls access.
Each operation owns and closes its client unless you pass a borrowed `client=`
to the constructor. These options select the source
workspace for `push_file` and the destination workspace for `pull_file`. They
do not change the device's credentials.

`push_file` requires a full device path, including the filename, and returns
`None`. `pull_file` uploads bytes under the device path's basename and returns
the new account `WorkspaceFile`. The temporary upload file is removed even if
the upload fails. Use `device.list_files(directory)` to get core `FileEntry`
values from the phone.

`device.install_app` returns core's `InstalledApp`. Use `AppIdentity` to select
a package and optional version from the cloud device's own app library; this
does not transfer an app between accounts. For a local Android backend, use a
local APK instead.

Downloads accept an existing directory or a file path. A string ending in `/`
creates a directory. Uploaded app deletion removes files and metadata; it does
not uninstall the app from a phone. Deletions cannot be undone.

| File | Purpose |
| --- | --- |
| [workspace.py](workspace.py) | Account app and file operations and transfers through `AsyncDevice`. |

See [core topics](README.md) and [cloud clients](../clients/cloud/README.md).
