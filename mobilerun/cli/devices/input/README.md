# Device input

`mobilerun device input` contains tap, long-press, swipe, type and press commands.
Clipboard commands require a supported backend. `clipboard get` prints clipboard text;
`clipboard set TEXT` acknowledges without printing the text. Bare clipboard
opens its menu on a terminal or shows help.

The CLI selects the device before prompting for missing input. Use `--device`
when supplying a device without all positional operands.
`long-press` uses a one-second swipe in place and requires swipe support.

```sh
mobilerun device input tap 200 200 emulator-5554
mobilerun device input clipboard get "$CLOUD_DEVICE_ID"
mobilerun device input clipboard set "hello" "$CLOUD_DEVICE_ID"
```

| Files | Purpose |
| --- | --- |
| `tap.py`, `long_press.py`, `swipe.py` | Coordinate input |
| [`../utils/coordinates.py`](../utils/coordinates.py) | Prompt for and validate a missing coordinate |
| `press.py`, `type.py` | System keys and text entry |
| [`clipboard/`](clipboard/README.md) | Clipboard commands |
