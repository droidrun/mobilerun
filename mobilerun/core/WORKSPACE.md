# Workspace assets

`Workspace` manages account-wide files and apps, independently of a phone.
Create a `Workspace` to bind the account and billing settings once. Operations
that transfer to or from a phone take a `mobilerun_core.AsyncDevice`.

## Quick example

These operations use a cloud account; uploaded storage or other resources may incur charges.

```python
from pathlib import Path

from mobilerun import Workspace

# Use an existing core AsyncDevice as `device`.
workspace = Workspace()
file = await workspace.upload_file("photo.jpg", billing="paid")
files = await workspace.list_files()
path = await workspace.download_file(file.id, ".")
await workspace.push_file(file, device, "/sdcard/Download/photo.jpg")
# Set scan_media=True for Android media indexing after the push.
copy = await workspace.pull_file(device, "/sdcard/Download/photo.jpg", billing="paid")
await workspace.delete_file(file.id)

app = await workspace.upload_app("counter.apk", billing="paid")
apps = await workspace.list_apps()
installed = await device.install_app(app.identity)
await device.install_app(Path("counter.apk"))  # or install a local APK
await workspace.delete_app(app.resource_id)
```

Use `app.resource_id` for workspace operations. `app.identity.app_id` is the
Android package name or iOS bundle ID used on the device.

The constructor accepts `api_key=`, `base_url=`, and `billing=` overrides.
Credentials default to `MOBILERUN_API_KEY`, then saved login. Billing defaults
to `MOBILERUN_BILLING` (`paid` if unset).
File uploads (including `pull_file`) and APK uploads require `paid` because
workspace storage is metered. Per-call `billing=` overrides the workspace mode.
Listing, downloads, deletion, and failed-upload cleanup remain `no_commerce`.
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
