# skills/cli/

Exposes commands to list, inspect, install and uninstall bundled skills.

```sh
mobilerun skills list
mobilerun skills install --all --agent codex
```

See [skills](../README.md).

Run `mobilerun skills install` to choose Everything, Bundle (folders), or
Single (flat skills), then an agent. Type to filter the selection, Tab to toggle
items and Enter to install.
In scripts use `install --all`, `install bundle mobile-harness`, or `install single NAME`
with `--agent codex`; both modes also accept `--all`.

Keep skill command presentation here; skill installation logic lives in `skills/`.

## Files

| File | Purpose |
| --- | --- |
| `__init__.py`, `group.py` | Expose the skills command group. |
| `common.py` | Shared skill command options. |
| `install.py`, `uninstall.py` | Install or remove managed skills. |
| `list.py`, `show.py` | Discover skills and inspect their contents. |

**Depends on / used by:** Uses `skills`, `config.settings` and `cli.base`; registered by the main CLI.

`bundle` and `single` are reserved mode names.
