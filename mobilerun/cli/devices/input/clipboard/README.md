# Clipboard commands

Get clipboard text on stdout or set text without echoing the supplied value.
The selected device must support the requested clipboard action; otherwise the
command reports it as unsupported. Local Android over ADB requires the Portal
app with clipboard support. `set` prompts for missing text only after selecting
a device that supports clipboard writes.
Bare invocation presents the get/set menu in an interactive terminal; both `-h`
and `--help` show help. The [shared target selector](../../base/README.md) opens
and closes the core device handle.

```sh
mobilerun device input clipboard get "$CLOUD_DEVICE_ID"
```

| File | Purpose |
| --- | --- |
| `get.py` | Read and print clipboard text |
| `set.py` | Set clipboard text and acknowledge success |
