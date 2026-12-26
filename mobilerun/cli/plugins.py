"""Inspect plugin metadata without loading implementations by default."""

import json

import click

from mobilerun.addons import plugins as registry
from mobilerun.addons.settings import (
    CLI_ENTRY_POINT_GROUP,
    OPERATOR_CLI_ENTRY_POINT_GROUP,
    OPERATOR_ENTRY_POINT_GROUP,
)
from mobilerun.cli.base.menu import MenuGroup
from mobilerun.core.operator.helpers.plugins import load_operator_entry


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
    """List installed plugin entry points and their distributions."""
    from mobilerun.cli.app import (
        MACRO_HANDOFF_ENTRY_POINT_GROUP,
        reserved_command_names,
    )

    reserved = reserved_command_names()
    rows = []
    for group in (
        CLI_ENTRY_POINT_GROUP,
        OPERATOR_ENTRY_POINT_GROUP,
        OPERATOR_CLI_ENTRY_POINT_GROUP,
        MACRO_HANDOFF_ENTRY_POINT_GROUP,
    ):
        entries = sorted(
            registry.installed_entries(group),
            key=lambda ep: (ep.name, str(ep.value)),
        )
        selected = registry.discover(group, entries=entries)
        for entry in entries:
            status = "not checked"
            if selected.get(entry.name) is not entry or (
                group == CLI_ENTRY_POINT_GROUP and entry.name in reserved
            ):
                status = "shadowed"
            elif check:
                try:
                    if group == OPERATOR_ENTRY_POINT_GROUP:
                        load_operator_entry(entry)
                        valid = True
                    elif group == OPERATOR_CLI_ENTRY_POINT_GROUP:
                        from mobilerun.cli.agent import operator_options

                        operator_options(entry.name, registry.load_entry(entry))
                        valid = True
                    elif group == CLI_ENTRY_POINT_GROUP:
                        expected = (
                            click.Group if entry.name == "agent" else click.Command
                        )
                        valid = isinstance(registry.load_entry(entry), expected)
                    else:
                        valid = callable(registry.load_entry(entry))
                    status = "ok" if valid else "broken"
                except Exception:
                    status = "broken"
            dist = entry.dist
            rows.append(
                {
                    "distribution": (registry.distribution_name(entry)),
                    "version": dist.version if dist else "unknown",
                    "group": group,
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
