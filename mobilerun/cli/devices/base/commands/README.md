# Device Click command classes

Customize parsing or preflight before a device handler runs. For example,
`device cloud rename -d ID "New name"` binds the positional argument to the name.

| File | Purpose |
| --- | --- |
| `rename.py` | Bind the phone name when `--device` supplies the ID |
| `resume.py` | Reject blocked billing before looking up a phone |
| `source.py` | Treat the lone positional as the device when an app or file ID supplies the transfer source |

See [device command decorators](../README.md).
