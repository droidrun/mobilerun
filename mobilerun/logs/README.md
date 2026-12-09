# logs/

Shared logging handlers, action logging, and progress output.

**What belongs here / what doesn't:** Put logging configuration and handlers here, not command or feature logic.

## Contents

| Path | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `actions.py` | Safe summaries for core hooks, recorded rows and cloud task progress |
| `handlers.py` | Logging setup and CLI/TUI handlers |
| `progress.py` | Progress output to stderr |

## Quick example

```python
from mobilerun.logs.handlers import CLILogHandler, configure_logging

configure_logging(debug=True, handler=CLILogHandler())
```

This replaces handlers on the `mobilerun` logger and sets its level to DEBUG.
See [configuration](../config/README.md) and [CLI commands](../cli/README.md).

A core `AsyncDevice` does not log its actions by default. Use the formatter
with a hook, or with a schema-3 recording's `step.action` and `step.args`:

```python
import logging

from mobilerun_core import ActionEvent, AsyncDevice

from mobilerun.logs.actions import format_action

async def report(_phone: AsyncDevice, event: ActionEvent) -> None:
    summary = format_action(event.name, event.arguments)
    if summary is not None:
        logging.getLogger("mobilerun.actions").info("%s", summary)

async def tap_with_logging(phone: AsyncDevice) -> None:
    async with phone.use_action_hooks(after=report):
        await phone.tap(10, 20)  # tap (10, 20)
```

Both `type` and `type_secret` render as `type`, without input values. The formatter
never prints hook results, exceptions, element contents or extension arguments.
Core allows one hook pair per phone; use a single hook scope, not a second
installer alongside an active [recording](../core/runs/README.md).

Agent logging supports `quiet`, `normal` (default), `verbose`, and `debug`.
Set `logging.level` in the configuration file or `MOBILERUN_LOG_LEVEL` in
the environment. For `agent run`, `--quiet`, `--verbose`, `--debug`, and
`--no-debug` override both. The legacy `logging.debug: true` selects debug
when no environment or CLI level overrides it.
`-q` is an alias for `--quiet`; `--verbose` has no short alias because `-v`
continues to mean `--remote`.

**Depends on / used by:** Uses Python logging and presentation dependencies; used by CLI and framework code.
