# Clipboard commands

Get clipboard text on stdout or set text without echoing the supplied value.
The selected device must support the requested clipboard action; otherwise the
command reports it as unsupported. `set` prompts for missing text after
selecting the device.
Bare invocation presents the get/set menu; both `-h` and `--help` show help.
The commands borrow a core async device through the [shared target selector](../../base/README.md).

```sh
mobilerun device input clipboard get "$CLOUD_DEVICE_ID"
```

| File | Purpose |
| --- | --- |
| `get.py` | Read and print clipboard text |
| `set.py` | Set clipboard text and acknowledge success |
