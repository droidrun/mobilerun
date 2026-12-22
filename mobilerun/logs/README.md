# logs/

Shared logging handlers and progress output.

**What belongs here / what doesn't:** Put logging configuration and handlers here, not command or feature logic.

## Contents

| Path | Purpose |
| --- | --- |
| `__init__.py` | Package marker |
| `handlers.py` | Logging setup and CLI/TUI handlers; value types live in [models/logging.py](../models/logging.py). |
| `progress.py` | Progress output to stderr |

## Quick example

```python
from mobilerun.logs.handlers import CLILogHandler, configure_logging

configure_logging(debug=True, handler=CLILogHandler())
```

This replaces handlers on the `mobilerun` logger and sets its level to DEBUG.
See [configuration](../config/README.md) and [CLI commands](../cli/README.md).

Agent action summaries and hosted task progress formatting live in `mobilerun-agents`.

**Depends on / used by:** Uses Python logging and presentation dependencies; used by CLI and framework code.
