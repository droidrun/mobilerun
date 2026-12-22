# Optional add-ons

The base package discovers add-ons using installed distribution entry points.
Discovery reads metadata without importing the add-on. First-party mcp and skills commands use the same mechanism in the `mobilerun` distribution.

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

Declare `mobilerun>=2.0.0,<3` as a dependency. Define the literal integer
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

Each `mobilerun.cli` entry resolves to a Click command or group. Root help lists it without importing its implementation. Operator plugins and `mobilerun agent plugins --check` belong to `mobilerun-agents`.

Built-in command and alias names win over add-on CLI names. For duplicate plugin names, a single entry from the `mobilerun` distribution
wins over third-party entries. Other ambiguous duplicates are skipped with a
warning, rather than selected arbitrarily.
`mobilerun plugins list` shows each CLI entry point, distribution and version;
`--json` returns machine-readable rows. The default status is `not checked`;
`--check` loads unshadowed entries, checks their API version, and reports `ok`
or `broken` (without printing the import exception). Shadowed entries are
reported as `shadowed`.
`--check` imports and runs installed plugin code — use with trusted plugins only.

The `mobilerun/cli/plugins.py` module contains the top-level CLI for this
core-side concern; `mobilerun/addons/` owns discovery and shared contracts.

| File | Purpose |
| --- | --- |
| `plugins.py` | Discover and load installed entry points. |
| `settings.py` | Entry-point groups, built-in metadata and plugin defaults. |

See the [package map](../README.md) and [CLI](../cli/README.md).
