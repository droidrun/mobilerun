# Optional add-ons

The base package discovers add-ons using installed distribution entry points.
Discovery reads metadata without importing the add-on. First-party macro, mcp,
and skills commands use the same mechanism in the `mobilerun` distribution.
Sandbox registers its CLI group through the same entry-point mechanism.

## Write a plugin

Declare `mobilerun>=0.9.0` as a dependency. The base exposes the integer
`PLUGIN_API_VERSION` (currently `1`) in `mobilerun.version` and as
`mobilerun.PLUGIN_API_VERSION`. It increases on every breaking change to what an
add-on may import or implement. Add-ons can assert the supported integer at
import time.

Declare entry points in your add-on's `pyproject.toml`:

```toml
[project.entry-points."mobilerun.cli"]
example = "example_plugin.cli:command"

[project.entry-points."mobilerun.operators"]
inventory = "example_plugin.operators:InventoryOperator"

[project.entry-points."mobilerun.macro_handoff"]
agent_macro = "example_plugin.replay:handoff"
```

- `mobilerun.cli`: each value resolves to a `click.Command` or `click.Group`.
  Its name appears in root help. The implementation is imported when invoked,
  not when help is listed.
- `mobilerun.operators`: each value resolves to a concrete `Operator` subclass
  constructible with `extensions=` alone. Accept and forward that argument to
  `Operator.__init__` (or inherit its constructor). Register a class, not a
  factory or an instance. See [operator plugins](../core/operator/README.md#installed-operators).
- `mobilerun.macro_handoff`: `agent_macro` resolves to a **plain callable**, not a
  Click-decorated callback. The base invokes it with keyword arguments
  `provider: str | None`, `model: str | None`, `path: str` (the pinned JSONL
  version), `target: str | None` (the requested device), `device_kind: str | None`,
  `tcp: bool | None`, `base_url: str | None`, `delay: float`, `start_from: int`,
  `max_steps: int | None`, `debug: bool`, `dry_run: bool`,
  `state_timeout: float`, `state_threshold: float`,
  `config_path: str | None`, and `yes: bool` (explicit paid-SMS consent). It
  owns configuration and replay. Forward the parsed options to `run_replay`;
  it resolves the target and opens the core connection. Replay only loads the
  callable when agent fallback is requested.

Built-in command and alias names win over add-on CLI names. For duplicate plugin names, a single entry from the `mobilerun` distribution
wins over third-party entries. Other ambiguous duplicates are skipped with a
warning, rather than selected arbitrarily.
`mobilerun plugins list` shows each entry point, distribution and version;
`--json` returns machine-readable rows. The default status is `not checked`;
`--check` loads unshadowed entries and reports `ok` or `broken` (without
printing the import exception). Shadowed entries are reported as `shadowed`.
Loading during `--check` can execute plugin import code.

Test your installed distribution without devices or network calls. For example,
with a fake `run_replay` and configuration loader:

```python
from importlib.metadata import entry_points

def test_handoff(monkeypatch):
    from example_plugin import replay
    calls = []
    monkeypatch.setattr(replay, "run_replay", lambda *a, **kw: calls.append((a, kw)))
    # Also replace the configuration loader with a fake.
    ep = next(ep for ep in entry_points(group="mobilerun.macro_handoff")
              if ep.name == "agent_macro")
    ep.load()(provider=None, model=None, path="/macros/routine/v1.jsonl", target=object(),
              delay=0.0, start_from=1, max_steps=None, debug=False,
              dry_run=False, state_timeout=1.0, state_threshold=0.5,
              config_path=None, yes=False)
    assert calls[0][1]["path"] == "/macros/routine/v1.jsonl"
```

The `mobilerun/cli/plugins.py` module contains the top-level CLI for this
core-side concern; `mobilerun/addons/` owns discovery and shared contracts.

| File | Purpose |
| --- | --- |
| `plugins.py` | Discover and load installed entry points. |
| `settings.py` | Entry-point groups, built-in metadata and plugin defaults. |

See the [package map](../README.md) and [CLI](../cli/README.md).
