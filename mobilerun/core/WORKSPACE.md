# Workspace assets

`Workspace` manages account-wide files and apps, independently of a phone.
Create a `Workspace` to bind the account settings once. Operations
that transfer to or from a phone take a `mobilerun_core.Device`.

## Quick example

These operations use a cloud account; uploaded storage or other resources may incur charges.

```bash
mobilerun workspace apps upload app.apk
mobilerun workspace files upload photo.jpg
```

An upload can update an existing library app. Delete only assets this example
created. The APK and `/sdcard` path below are Android-specific.

```python
from pathlib import Path

from mobilerun import Workspace

# Use an existing core Device as `device`.
workspace = Workspace()
info = await workspace.info()  # owner_id, user_id, auth_method, optional api_key_id
file = await workspace.upload_file("photo.jpg")
files = await workspace.list_files()
path = await workspace.download_file(file.id, ".")
await workspace.push_file(file, device, "/sdcard/Download/photo.jpg")
# Set scan_media=True for Android media indexing after the push.
copy = await workspace.pull_file(device, "/sdcard/Download/photo.jpg")
await workspace.delete_file(file.id)

app = await workspace.upload_app("counter.apk")
apps = await workspace.list_apps()
installed = await device.install_app(app.identity)
await device.install_app(Path("counter.apk"))  # or install a local APK
# Only if this example created a new library entry:
# await workspace.delete_app(app.resource_id)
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
| [workspace.py](workspace.py) | Account app and file operations and transfers through `Device`. |

See [core topics](README.md) and [cloud clients](../clients/cloud/README.md).
