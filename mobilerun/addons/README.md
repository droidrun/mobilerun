# Optional add-ons

The base package discovers add-ons using installed distribution entry points.
Discovery reads metadata without importing the add-on. First-party macro, mcp,
and skills commands use the same mechanism in the `mobilerun` distribution.

## Write a plugin

To add a CLI command, install a distribution with this entry point:

```toml
[project.entry-points."mobilerun.cli"]
hello = "example_plugin.cli:hello"
```

```python
# example_plugin/cli.py
import click

PLUGIN_API_VERSION = 1

@click.command()
def hello():
    click.echo("Hello from a plugin")
```

`mobilerun hello` prints the greeting. `mobilerun plugins list` reads metadata;
`mobilerun plugins list --check` imports plugin code, so check trusted plugins
only. Install the package in the same environment as Mobilerun first.

Declare `mobilerun>=1.0.0,<2` as a dependency. Define the literal integer
`PLUGIN_API_VERSION = 1` at module level in each module named before `:` in
your entry points. Multiple entries in one module share that declaration.
The framework imports the entry module before checking its version, so plugin
import-time code runs. It requires an
exact match with `mobilerun.PLUGIN_API_VERSION` (currently `1`). Use the version the add-on
was tested against; do not copy it from the running framework. Missing or
incompatible declarations raise `mobilerun.errors.PluginAPIVersionError`.
Discovery does not check the version or import the plugin. Loading checks the
imported module before resolving the export.
The same check applies to bundled plugins.

Declare entry points in your add-on's `pyproject.toml`:

```toml
[project.entry-points."mobilerun.cli"]
example = "example_plugin.cli:command"

[project.entry-points."mobilerun.operators"]
inventory = "example_plugin.operators:InventoryOperator"

[project.entry-points."mobilerun.macro_handoff"]
agent_macro = "example_plugin.replay:handoff"
```

In this example, define the constant in `example_plugin/cli.py`,
`example_plugin/operators.py`, and `example_plugin/replay.py`:

```python
PLUGIN_API_VERSION = 1
```

- `mobilerun.cli`: each value resolves to a `click.Command` or `click.Group`.
  Its name appears in root help. The implementation is imported when invoked,
  not when help is listed.
- `mobilerun.operators`: each value resolves to a concrete `Operator` subclass
  constructible with `tools=` alone. Accept and forward that argument to
  `Operator.__init__`, or inherit its constructor. Existing plugins with
  `extensions=` keep working. See [operator plugins](../core/operator/README.md#installed-operators).
- `mobilerun.macro_handoff`: `agent_macro` resolves to a **plain callable**, not a
  Click-decorated callback. The base invokes it with keyword arguments
  `provider: str | None`, `model: str | None`, `path: str` (the pinned JSONL
  version), `target: str | None` (the requested device), `device_kind: str | None`,
  `tcp: bool | None`, `base_url: str | None`, `delay: float`, `start_from: int`,
  `max_steps: int | None`, `debug: bool`, `dry_run: bool`,
  `state_timeout: float`, `state_threshold: float`,
  `config_path: str | None`, and `yes: bool` (explicit paid-SMS consent). It
  owns configuration and replay. With `--on-mismatch agent`, the CLI also passes
  `mask=True` for `--mask` and `mask_recording=True` for `--mask-recording`.
  Unset flags are omitted so existing handoffs keep working. Consume these
  options in the agent and forward the remaining options to `run_replay`;
  it resolves the target and opens the core connection. Replay only loads the
  callable when agent fallback is requested.

Built-in command and alias names win over add-on CLI names. For duplicate plugin names, a single entry from the `mobilerun` distribution
wins over third-party entries. Other ambiguous duplicates are skipped with a
warning, rather than selected arbitrarily.
`mobilerun plugins list` shows each entry point, distribution and version;
`--json` returns machine-readable rows. The default status is `not checked`;
`--check` loads unshadowed entries, checks their API version, and reports `ok`
or `broken` (without printing the import exception). Shadowed entries are
reported as `shadowed`.
`--check` imports and runs installed plugin code — use with trusted plugins only.

Test your installed distribution without devices or network calls. For example,
with a fake `run_replay` and configuration loader:

```python
from mobilerun.addons.plugins import load

def test_handoff(monkeypatch):
    from example_plugin import replay
    calls = []
    monkeypatch.setattr(replay, "run_replay", lambda *a, **kw: calls.append((a, kw)))
    # Also replace the configuration loader with a fake.
    handoff = load("mobilerun.macro_handoff", "agent_macro")
    handoff(provider=None, model=None, path="/macros/routine/v1.jsonl", target="fake",
            device_kind=None, tcp=None, base_url=None, delay=0.0, start_from=1,
            max_steps=None, debug=False, dry_run=False, state_timeout=1.0,
            state_threshold=0.5, config_path=None, yes=False)
    assert calls[0][1]["path"] == "/macros/routine/v1.jsonl"
```

The `mobilerun/cli/plugins.py` module contains the top-level CLI for this
core-side concern; `mobilerun/addons/` owns discovery and shared contracts.

| File | Purpose |
| --- | --- |
| `plugins.py` | Discover and load installed entry points. |
| `settings.py` | Entry-point groups, built-in metadata and plugin defaults. |

See the [package map](../README.md) and [CLI](../cli/README.md).
