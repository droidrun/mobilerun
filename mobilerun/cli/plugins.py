"""Inspect plugin metadata without loading implementations by default."""

import json

import click

from mobilerun.addons import plugins as registry
from mobilerun.addons.settings import CLI_ENTRY_POINT_GROUP
from mobilerun.cli.base.menu import MenuGroup


@click.group(cls=MenuGroup)
def plugins() -> None:
    """Inspect installed Mobilerun plugins."""


@plugins.command("list")
@click.option(
    "--check",
    is_flag=True,
    help="Imports and runs installed plugin code — use with trusted plugins only.",
)
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON.")
def list_plugins(check: bool, as_json: bool) -> None:
    """List installed CLI plugins and their distributions."""
    from mobilerun.cli.app import reserved_command_names

    reserved = reserved_command_names()
    entries = sorted(
        registry.installed_entries(CLI_ENTRY_POINT_GROUP),
        key=lambda ep: (ep.name, str(ep.value)),
    )
    selected = registry.discover(CLI_ENTRY_POINT_GROUP, entries=entries)
    rows = []
    for entry in entries:
        status = "not checked"
        if selected.get(entry.name) is not entry or entry.name in reserved:
            status = "shadowed"
        elif check:
            try:
                valid = isinstance(registry.load_entry(entry), click.Command)
                status = "ok" if valid else "broken"
            except Exception:
                status = "broken"
        dist = entry.dist
        rows.append(
            {
                "distribution": registry.distribution_name(entry),
                "version": dist.version if dist else "unknown",
                "group": CLI_ENTRY_POINT_GROUP,
                "name": entry.name,
                "status": status,
            }
        )
    if as_json:
        click.echo(json.dumps(rows))
    elif not rows:
        click.echo("No plugins installed.")
    else:
        for row in rows:
            click.echo(
                f"{row['distribution']} {row['version']}  {row['group']}  {row['name']}  {row['status']}"
            )
