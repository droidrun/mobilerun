# Language commands

Get the cloud phone's BCP-47 locale or set a locale such as `de-DE`. Other backends
report unsupported operations explicitly. Both commands accept shared target flags.
`set` asks for approval unless you pass `--yes`.

```sh
mobilerun device settings language get
```

| Files | Purpose |
| --- | --- |
| `__init__.py` | Register the language group. |
| `get.py` | Print the locale from core. |
| `set.py` | Change the locale through core. |

See [device settings](../README.md).
