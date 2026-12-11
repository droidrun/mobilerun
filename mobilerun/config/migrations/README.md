# config/migrations/

Upgrades older saved configuration schemas to current versions.

Keep versioned migration functions and their runner here; runtime settings belong in `config/settings.py`.

## Quick example

```python
from mobilerun.config.migrations import CURRENT_VERSION, migrate

config = migrate({"_version": CURRENT_VERSION})
print(config["_version"])
```

`migrate` transforms the supplied mapping; the config loader handles any file
backup and persistence. See [configuration](../README.md).

The current schema is v008. Only v003 changes base settings. Earlier versions
gain `device.auto_setup: true` when unset; versions v002 and v004–v008 do not
transform any values. Unmodeled data stays in the original file for other
consumers to migrate independently.

## Files

| Path | Purpose |
| --- | --- |
| `__init__.py`, `runner.py` | Export, discover and run migrations |
| `v003_add_auto_setup.py` | Add device auto-setup |

**Depends on / used by:** Uses Python import machinery; called by the configuration loader.
