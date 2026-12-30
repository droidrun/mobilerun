# Device settings

`mobilerun device settings` contains `location get/set/reset`, `language get/set`
and `timezone get/set`. Commands use `mobilerun_core.Device`. Reads do not
require approval. The CLI asks for approval before set or reset; pass `--yes` to
approve without a prompt. In a terminal, omitted setting values are prompted for
after device selection, except latitude and longitude for location set, which are
required arguments. If omitted in a terminal, they are prompted for before device selection.
Use `--device` to name the device when omitting values.
Unsupported backends report an error. Location get accepts `--json`.

```sh
mobilerun device settings location set 52.52 13.40 emulator-5554 --yes
```

| Files | Purpose |
| --- | --- |
| `__init__.py` | Register the settings group. |
| [language/](language/) | Read or set the locale. |
| [location/](location/) | Read, set, or reset location. |
| [timezone/](timezone/) | Read or set the timezone. |
