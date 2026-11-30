# Clipboard commands

On a cloud device, get clipboard text on stdout or set text without echoing the
supplied value. If the selected target is not a cloud device, both commands
report that a cloud device ID is required and exit without accessing its
clipboard. `set` prompts for missing text after selecting the device.
Bare invocation presents the get/set menu; both `-h` and `--help` show help.
The commands borrow a core async device through the [shared target selector](../../base/README.md).

```sh
mobilerun device input clipboard get "$CLOUD_DEVICE_ID"
```

| File | Purpose |
| --- | --- |
| `get.py` | Read and print clipboard text |
| `set.py` | Set clipboard text and acknowledge success |
