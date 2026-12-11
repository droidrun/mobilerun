# macro/cli/

Exposes commands to list and replay recorded macros.

```sh
mobilerun macro list
mobilerun macro replay open-settings --dry-run
mobilerun macro replay open-settings emulator-5554
mobilerun macro replay ~/.config/mobilerun/macros/open-settings/v1.jsonl emulator-5554
```

Names and folders select the latest numeric version. An exact JSONL file pins
that version. Use `mobilerun macro path` to locate your macro store. `--start-from`
selects a one-based row position, while preview and mismatch output show the
original recorded step ID. `--dry-run` previews the selected actions without a
device and omits private arguments and screen evidence. Live replay asks for
consent before selecting a device if the selected steps may send SMS; use
`--yes` to skip the consent prompt. If enabled in the device config, Android
Portal auto-setup runs before connection and also requires confirmation or
`--yes`. This flag does not approve gated actions recorded in the macro. The
CLI passes an opened core `AsyncDevice` to the macro operator.
Local credentials come from the selected config; Python callers of `run_replay`
can also supply `extensions=`. Strict replay denies gated core actions after
attachment. A handoff can supply a scoped `hitl_gate=` separately from SMS
consent. Files must use row schema 3.

See [recording and replay](../README.md). Cloud devices can incur charges.

Keep Click commands here; recording and playback implementations live in `macro/`.

## Files

| File | Purpose |
| --- | --- |
| `__init__.py`, `group.py` | Expose the macro command group. |
| `list.py` | List recorded macros. |
| `replay.py` | Parse options and replay a macro without agent dependencies. |

**Depends on / used by:** Uses `macro`, `cli.base`, device selection, configuration and credentials; registered by the main CLI.
