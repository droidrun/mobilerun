# Device Click command classes

Customize parsing or preflight before a device handler runs. For example,
`device cloud rename -d ID "New name"` binds the positional argument to the name.

| File | Purpose |
| --- | --- |
| `rename.py` | Bind the phone name when `--device` supplies the ID |
| `source.py` | Treat the lone positional as the device when `--app-id` or `--file-id` supplies the source and `--device` is omitted |

See [device command decorators](../README.md).
