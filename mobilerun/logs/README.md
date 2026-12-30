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

A core `Device` does not log its actions by default. Use the formatter with
a hook, with the `action` and `args` fields of a schema-3 JSON row, or with
`step.action.name` and `step.action.arguments` on a parsed `RunStep`:

```python
import logging

from mobilerun_core import ActionEvent, Device

from mobilerun.logs.actions import format_action

async def report(_phone: Device, event: ActionEvent) -> None:
    summary = format_action(event.name, event.arguments)
    if summary is not None:
        logging.getLogger("mobilerun.actions").info("%s", summary)

async def tap_with_logging(phone: Device) -> None:
    async with phone.use_action_hooks(after=report):
        await phone.tap(10, 20)  # tap (10, 20)
```

Both `type` and `type_secret` render as `type`, without input values. The formatter
never prints hook results, exceptions, element contents or extension arguments.
Core allows one hook pair per phone; use a single hook scope, not a second
installer alongside an active [recording](../core/runs/README.md).

The base CLI uses INFO by default and DEBUG with the global `--debug` flag.
With `mobilerun-agents` 0.2.2, `mobilerun --debug agent run …` enables agent
debug output. Set `MOBILERUN_LOG_LEVEL=debug` to enable agent and transport
debug output; the framework's guarded cloud requests still suppress transport
logs. The other accepted values do not change CLI verbosity. The CLI does not
use `logging.level` or `logging.debug` from `config.yaml` to set its log level.

**Depends on / used by:** Uses Python logging and presentation dependencies; used by CLI and framework code.
