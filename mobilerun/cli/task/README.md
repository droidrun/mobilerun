# Cloud task CLI

Inspect and stop existing Mobilerun Cloud tasks without the agent add-on.
Sign in with `mobilerun account login` or set `MOBILERUN_API_KEY` first.

```sh
mobilerun task status TASK_ID --json
mobilerun task stop TASK_ID
mobilerun task stop TASK_ID --yes --json
```

`status` shows the current state and available results. `stop` asks for
confirmation in a terminal and requires `--yes` in automation. It reports
whether a stop was requested or the task was already finished. Both commands
support `--json` and do not make purchases.

| File | Purpose |
| --- | --- |
| `__init__.py` | CLI package marker. |
| `group.py` | Command group, confirmation, and task output. |

The commands use the bound `Tasks` adapter from the [cloud clients](../../clients/cloud/) and [CLI helpers](../base/).
