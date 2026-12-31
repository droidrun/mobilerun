# Device apps

`mobilerun device app` lists, installs, uninstalls, starts and stops apps.
`open` opens URLs and deep links. Start, stop and uninstall offer installed-app
choices when no package is supplied in an interactive terminal, with manual entry.
Every command accepts `[DEVICE]` or `--device/-d`.
Install accepts an APK path or `--app-id` for workspace apps on a cloud phone.
Install and uninstall ask for approval in a terminal. Installing a local APK on
a cloud phone also asks for upload approval. For automation, pass `--yes`.
`list --json` uses `app_id` for both Android package names and iOS bundle IDs.

```sh
mobilerun device app list emulator-5554
mobilerun device app install ./example.apk emulator-5554 --yes
```

| Files | Purpose |
| --- | --- |
| `install.py`, `uninstall.py` | Install and remove apps |
| `list.py` | List installed apps as a table or JSON |
| `start.py`, `stop.py`, `open.py` | Launch or stop an app, or open a URL |

See [device commands](../README.md) for shared target options.
