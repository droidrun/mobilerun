# devices/

CLI commands and helpers for selecting and controlling devices.

## Quick example

```sh
mobilerun device list
mobilerun device input tap 200 200 emulator-5554
```

Cloud devices can incur charges.

Device actions accept a device ID as a positional argument (usually last) or via `--device`.
Without one, `ANDROID_SERIAL` (unless a non-Android device type is selected) or the configured default is used. Otherwise, in a
terminal, local and authenticated cloud devices are discovered without creating a
device. A single match is used automatically; multiple matches prompt for a choice.
Non-interactive use requires an explicit ID, `ANDROID_SERIAL`, or a configured default.

`mobilerun device list` (including `--json`) shows ADB states such as `offline`
and `unauthorized`. Listing does not require approval. These devices are marked
as not ready in the `set-default` picker and are excluded from automatic command
target selection.

Run `mobilerun device set-default` to choose a default from a picker, pass a
known device ID, or provide a network address such as `host:5555`. The picker
also offers an address-entry option for devices not yet discovered. Run
`mobilerun device unset-default` to clear the default; network defaults are also
disconnected from ADB. Pass a different network address to disconnect that device
without clearing the default.
Changing an ADB network connection requires confirmation or `--yes`.
Choosing an existing ID or clearing a non-network default doesn't need approval.

## Environment controls

```sh
mobilerun device settings location get
mobilerun device settings location get --json
mobilerun device settings location set 52.52 13.40
mobilerun device settings location reset
mobilerun device settings language get
mobilerun device settings language set de-DE
mobilerun device settings timezone get
mobilerun device settings timezone set Europe/Berlin
mobilerun device input clipboard get "$CLOUD_DEVICE_ID"
mobilerun device input clipboard set "hello" "$CLOUD_DEVICE_ID"
mobilerun device app open https://example.com
```

All commands use the normal device selection and accept `[DEVICE]` or `--device`.
Clipboard get and set require a supported backend; local Android over ADB requires Portal clipboard support.
Support varies by backend; devices are provided by `Device`, `LocalDevices` and `LocalSetup` from `mobilerun_core`.
Emulators retain their last fixed location; reset is unsupported, so set a new one instead.
Reading location is supported on cloud devices; local Android, iOS and remote devices report it as unsupported. The cloud API returns coordinates without a mocked-status flag.

## Command tree

Top-level commands: `list`, `set-default`, `unset-default`, `ping`, `setup`.
Subgroups: `app`, `file`, `input`, `screen`, `settings`, `cloud`.
Package directories mirror these groups, with the group entry in `__init__.py`.
Commands that accept both `[DEVICE]` and `--device/-d` reject conflicting values.

| Path | Purpose |
| --- | --- |
| `group.py`, `list.py`, `set_default.py`, `unset_default.py`, `ping.py`, `setup.py` | Root device commands |
| [base/](base/README.md) | Shared Click plumbing and core client ownership |
| [utils/](utils/README.md) | Target routing, safe labels, approval, and prompts |
| [app/](app/README.md), [cloud/](cloud/README.md) | Apps and cloud lifecycle |
| [file/](file/README.md), [input/](input/README.md), [screen/](screen/README.md), [settings/](settings/README.md) | File transfer, input, screen and environment controls |

See the [CLI overview](../README.md).

The old flat commands are no longer registered. Use their grouped replacements:

| Old command | Current command |
| --- | --- |
| `device screenshot` | `device screen screenshot` |
| `device ui` | `device screen ui` |
| `device tap` | `device input tap` |
| `device swipe` | `device input swipe` |
| `device long-press` | `device input long-press` |
| `device type` | `device input type` |
| `device press` | `device input press` |
| `device apps` | `device app list` |
| `device start` | `device app start` |

`mobilerun doctor [SERIAL]` diagnoses without installing/updating Portal or enabling
accessibility. A missing TCP forward is a warning; an existing forward that
cannot reach Portal is a failure. Failed checks exit 1; warnings alone do not
fail. Use `mobilerun doctor SERIAL --fix` to request repairs. Like
`mobilerun device setup SERIAL`, repairs require confirmation or `--yes`.
